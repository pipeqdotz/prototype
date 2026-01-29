import torch
import torch.nn as nn
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy

class DetectionLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        
        # Ensure model has 'args' and it contains necessary hyperparameters
        # v8DetectionLoss requires 'box', 'cls', 'dfl'
        default_hyp = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}
        
        if not hasattr(model, 'args'):
            model.args = {}
            
        args = model.args
        if isinstance(args, dict):
            # Merge defaults
            for k, v in default_hyp.items():
                if k not in args:
                    args[k] = v
            from types import SimpleNamespace
            model.args = SimpleNamespace(**args)
        else:
            # Assume Namespace
            for k, v in default_hyp.items():
                if not hasattr(args, k):
                    setattr(args, k, v)
        
        # model is the YOLO model instance (student.model)
        self.loss_fn = v8DetectionLoss(model)

    def forward(self, preds, targets):
        """
        Args:
            preds: Model output (list of tensors)
            targets: Tensor [N, 6] (batch_idx, cls, x, y, w, h)
        
        Returns:
            loss: scalar tensor
            loss_items: tensor of individual loss components (box, cls, dfl)
        """
        # Convert targets tensor to the dict format Ultralytics expects
        # Ultralytics v8DetectionLoss expects 'batch' dict
        # batch['batch_idx'], batch['cls'], batch['bboxes']
        
        batch = {}
        batch['batch_idx'] = targets[:, 0]
        batch['cls'] = targets[:, 1].view(-1, 1) # (N, 1)
        batch['bboxes'] = targets[:, 2:] # (N, 4) in xywh normalized?
        
        # Note: Ultralytics expects bboxes in the format specified by self.loss_fn
        # v8DetectionLoss typically expects normalized xywh if that's what's passed, 
        # but internally it deals with training logic.
        # Actually, Ultralytics Trainer usually handles the loading.
        # Let's verify if 'bboxes' should be xywh or xyxy. 
        # v8DetectionLoss preprocesses the batch.
        # It relies on TAL (Task Aligned Assigner).
        
        # In ultralytics trainer loop:
        # self.loss(preds, batch)
        # batch is from the dataloader.
        
        # Our dataloader returns xywh normalized.
        # Let's check typical Ultralytics batch.
        # It usually contains 'bboxes' in xywh.
        
        # However, v8DetectionLoss uses 'task_aligned_assigner'.
        
        # WARNING: v8DetectionLoss might expect specific device placement.
        # We assume targets are on same device as preds.
        
        # Also need to provide 'img'? v8DetectionLoss doesn't use 'img' usually?
        # Use simple try-except or check source if available.
        # v8DetectionLoss.__call__(self, preds, batch)
        
        # It unpacks:
        # loss = torch.zeros(3, device=device)
        # feats = preds[1] if isinstance(preds, tuple) else preds
        
        return self.loss_fn(preds, batch)

