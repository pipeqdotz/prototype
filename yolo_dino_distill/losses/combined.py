import torch
import torch.nn as nn

class CombinedLoss(nn.Module):
    def __init__(self, det_loss_fn, distill_loss_fn):
        super().__init__()
        self.det_loss_fn = det_loss_fn
        self.distill_loss_fn = distill_loss_fn

    def forward(self, preds, targets, s_feat, t_feat, alpha=0.0):
        """
        Args:
            preds: YOLO predictions
            targets: Targets in dictionary format for YOLO loss or raw tensor
            s_feat: Student features
            t_feat: Teacher features
            alpha: Weight for distillation loss
        """
        # Detection Loss
        loss_det, loss_items = self.det_loss_fn(preds, targets)
        
        # Distillation Loss
        if alpha > 0:
            loss_distill = self.distill_loss_fn(s_feat, t_feat)
            total_loss = loss_det + (alpha * loss_distill)
        else:
            # When alpha is 0, we still need loss_distill to be a tensor for logging
            # and MUST ensure total_loss requires grad if loss_det does.
            loss_distill = loss_det.detach() * 0.0
            total_loss = loss_det
        
        return total_loss, loss_det, loss_distill, loss_items
