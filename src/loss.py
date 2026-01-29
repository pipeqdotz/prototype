import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillationLoss(nn.Module):
    """
    Computes Feature-Based Distillation Loss (MSE).
    Handles resolution mismatch via interpolation.
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            student_features: [B, C_s, H_s, W_s] (after Adapter projection)
            teacher_features: [B, C_t, H_t, W_t]
        """
        # Check if resolution matches
        if student_features.shape[-2:] != teacher_features.shape[-2:]:
            # Interpolate student to teacher resolution (or vice versa).
            # Usually upsampling student to teacher is better to preserve teacher detail,
            # but downsampling teacher to student is cheaper.
            # DINOv3 features might be 14x14 patches on high res image.
            # Let's align student to teacher.
            student_features = F.interpolate(
                student_features, 
                size=teacher_features.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        return self.mse(student_features, teacher_features)

class CombinedLoss(nn.Module):
    """
    Combines Detection Loss (from YOLO) and Distillation Loss.
    """
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.distill_loss_fn = DistillationLoss()
        
    def forward(self, detection_loss: torch.Tensor, student_features: torch.Tensor, teacher_features: torch.Tensor):
        dist_loss = self.distill_loss_fn(student_features, teacher_features)
        total_loss = detection_loss + (self.alpha * dist_loss)
        return total_loss, dist_loss
