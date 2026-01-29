import torch
import torch.nn as nn

class Adapter(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # Simple 1x1 conv to align channel dimensions
        self.proj = nn.Conv2d(in_c, out_c, 1)

    def forward(self, x):
        return self.proj(x)
