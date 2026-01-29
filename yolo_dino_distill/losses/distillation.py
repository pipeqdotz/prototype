import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureDistillLoss(nn.Module):
    def __init__(self, normalize=True):
        super().__init__()
        self.normalize = normalize
        self.mse = nn.MSELoss()

    def forward(self, student_feats, teacher_feats):
        """
        Args:
            student_feats: [B, C, H, W]
            teacher_feats: [B, C, H, W]
        """
        # Spatially align if needed
        if student_feats.shape[-2:] != teacher_feats.shape[-2:]:
            student_feats = F.interpolate(
                student_feats, 
                size=teacher_feats.shape[-2:], 
                mode="bilinear", 
                align_corners=False
            )

        if self.normalize:
            student_feats = F.normalize(student_feats, dim=1)
            teacher_feats = F.normalize(teacher_feats, dim=1)

        return self.mse(student_feats, teacher_feats)
