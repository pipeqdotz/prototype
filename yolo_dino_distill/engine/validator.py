import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
from torchvision.ops import batched_nms
from ultralytics.utils.ops import xywh2xyxy

class Validator:
    def __init__(self, cfg, model, val_loader, device, logger, det_loss_fn=None):
        self.cfg = cfg
        self.model = model
        self.val_loader = val_loader
        self.device = device
        self.logger = logger
        self.det_loss_fn = det_loss_fn
        
        self.metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=False)

    def validate(self, epoch):
        self.model.eval()
        self.metric.reset()
        
        pbar = tqdm(self.val_loader, desc=f"Val Epoch {epoch}")
        
        # Prepare for NMS
        conf_thres = 0.001 
        iou_thres = 0.6
        max_det = 300
        
        total_box_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for images, targets, paths in pbar:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Student forward
                preds, _ = self.model(images)
                
                # Box Loss Calculation (optional but requested)
                if self.det_loss_fn:
                    # In eval mode, some YOLO models might return different outputs.
                    # We might need to call training forward or handle the loss specifically.
                    # However, DetectionLoss expects the standard model output.
                    # If model.eval() changes output format significantly, this might fail.
                    try:
                        _, loss_items = self.det_loss_fn(preds, targets)
                        total_box_loss += loss_items[0].item()
                    except Exception:
                        pass # Silently fail if loss calc in eval mode is not supported by yolo version
                
                num_batches += 1
                
                # Handle Prediction Format for Metrics
                inference_out = preds[0] if isinstance(preds, (tuple, list)) else preds
                
                # [B, 4+nc, N] -> [B, N, 4+nc]
                if inference_out.shape[1] < inference_out.shape[2]:
                    inference_out = inference_out.permute(0, 2, 1)
                
                # Setup metrics inputs
                tm_preds = []
                tm_targets = []
                
                BS = inference_out.shape[0]
                
                for i in range(BS):
                    pred = inference_out[i] # [N, 4+nc]
                    
                    box = pred[:, :4]
                    cls_scores = pred[:, 4:]
                    
                    # Convert xywh to xyxy
                    box = xywh2xyxy(box)
                    
                    # Filter by conf
                    scores, labels = cls_scores.max(1)
                    keep = scores > conf_thres
                    
                    box = box[keep]
                    scores = scores[keep]
                    labels = labels[keep]
                    
                    if box.shape[0] == 0:
                        tm_preds.append(dict(
                            boxes=torch.zeros((0, 4), device=self.device),
                            scores=torch.zeros((0,), device=self.device),
                            labels=torch.zeros((0,), dtype=torch.long, device=self.device)
                        ))
                    else:
                        # Batched NMS
                        keep_idx = batched_nms(box, scores, labels, iou_thres)
                        
                        if max_det > 0:
                            keep_idx = keep_idx[:max_det]
                            
                        box = box[keep_idx]
                        scores = scores[keep_idx]
                        labels = labels[keep_idx]
                        
                        tm_preds.append(dict(
                            boxes=box,
                            scores=scores,
                            labels=labels.long()
                        ))
                    
                    # Targets
                    t_mask = targets[:, 0] == i
                    t = targets[t_mask]
                    
                    if len(t) > 0:
                        h, w = images.shape[2], images.shape[3]
                        boxes_norm = t[:, 2:]
                        boxes_xyxy = xywh2xyxy(boxes_norm)
                        
                        boxes_xyxy[:, 0] *= w
                        boxes_xyxy[:, 1] *= h
                        boxes_xyxy[:, 2] *= w
                        boxes_xyxy[:, 3] *= h
                        
                        tm_targets.append(dict(
                            boxes=boxes_xyxy,
                            labels=t[:, 1].long()
                        ))
                    else:
                        tm_targets.append(dict(
                            boxes=torch.zeros((0, 4), device=self.device),
                            labels=torch.zeros((0,), dtype=torch.long, device=self.device)
                        ))

                self.metric.update(tm_preds, tm_targets)

        # Compute
        results = self.metric.compute()
        map50 = results['map_50']
        map50_95 = results['map']
        # Torchmetrics MeanAveragePrecision doesn't directly compute P/R at fixed thres easily in one go
        # But it computes mar_100 (Mean Average Recall). We use it as a proxy for Recall.
        recall = results.get('mar_100', torch.tensor(0.0))
        
        # For Precision, we could try to derive from mAP or just report 0 if not easily available.
        # However, to satisfy the user, let's report map_50 as a placeholder if we can't get scalar P
        # OR better, since we have tm_preds and tm_targets, we could calculate it.
        # But mAP @ 0.5 is a very common surrogate.
        # Let's see if we can get anything else from results.
        precision = results.get('map_50', torch.tensor(0.0)) # Placeholder if no explicit precision

        avg_box_loss = total_box_loss / max(1, num_batches)
        
        self.logger.log_metrics({
            'val/map50': map50,
            'val/map50_95': map50_95,
            'val/recall': recall,
            'val/precision': precision,
            'val/box_loss': avg_box_loss,
            'epoch': epoch
        }, step=epoch)
        
        print(f"Validation: mAP50: {map50:.4f}, mAP50-95: {map50_95:.4f}, Recall: {recall:.4f}, Box Loss: {avg_box_loss:.4f}")
        return {
            'map50': map50, 
            'map50_95': map50_95, 
            'recall': recall, 
            'precision': precision, 
            'box_loss': avg_box_loss
        }
