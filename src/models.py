import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
import timm

class Adapter(nn.Module):
    """
    1x1 Convolution layer to map Student channels to Teacher channels.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        # Initialize weights
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class TeacherWrapper(nn.Module):
    """
    Wrapper for DINOv3 (using timm ViT as proxy if specific DINOv3 hub not available, 
    but assuming 'vit_giant/large_patch14_dinov2' or similar structure for now, 
    adjusting for DINOv3 specific naming if public).
    
    For the purpose of this request, we'll implement generic ViT feature extraction 
    compatible with DINO-style architectures.
    """
    def __init__(self, model_name: str = 'vit_large_patch14_dinov2.lvd142m'):
        super().__init__()
        # NOTE: Using a proxy timm model. Replace with actual DINOv3 hub loading if distinct.
        # Ideally: torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14') etc.
        # Here we use timm for robustness in this snippet.
        print(f"Loading Teacher Model: {model_name}")
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True) # num_classes=0 for features
        self.model.eval()
        
        # Freeze parameters
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.patch_size = self.model.patch_embed.patch_size[0]
        self.embed_dim = self.model.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts features and reshapes tokens to spatial map.
        x: [B, 3, H, W]
        Returns: [B, Embed_Dim, H_feat, W_feat]
        """
        B, C, H, W = x.shape
        # Ensure H, W are divisible by patch size
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"Input resolution ({H}x{W}) must be divisible by patch size ({self.patch_size})"
        
        with torch.no_grad():
            # Timm forward_features usually returns:
            # - CLS token + Patch tokens (if generic ViT)
            # - Or just patch tokens depending on config.
            # We use forward_features which gives [B, N, D] or [B, N+1, D]
            out = self.model.forward_features(x)
            
            # Check for CLS token
            # Typically timm ViTs have a class token.
            # If the sequence length matches (H//P * W//P) + 1, remove the first token.
            grid_h, grid_w = H // self.patch_size, W // self.patch_size
            num_patches = grid_h * grid_w
            
            if out.shape[1] == num_patches + 1:
                patch_tokens = out[:, 1:, :]
            elif out.shape[1] == num_patches: # registers or no cls token
                 patch_tokens = out
            else:
                 # Handle register tokens if present (DINOv2 often has 4 registers)
                 # This is heuristic; strict implementation needs model config inspection
                 registers = out.shape[1] - num_patches
                 patch_tokens = out[:, registers:, :]

            # Reshape: [B, N, D] -> [B, D, H_grid, W_grid]
            patch_tokens = patch_tokens.transpose(1, 2) # [B, D, N]
            feature_map = patch_tokens.reshape(B, self.embed_dim, grid_h, grid_w)
            
        return feature_map

class StudentWrapper(nn.Module):
    """
    Wrapper for YOLOv12 (or v8/v10/11) to extract features via hooks.
    """
    def __init__(self, model_path: str = 'yolov8n.pt', target_layer: str = 'model.21'):
        super().__init__()
        print(f"Loading Student Model: {model_path}")
        self.model = YOLO(model_path).model
        self.feature_maps = {}
        self.target_layer = target_layer
        
        # Register Hook
        self._register_hook()

    def _register_hook(self):
        def get_activation(name):
            def hook(model, input, output):
                self.feature_maps[name] = output
            return hook

        # Traverse to find the layer
        # YOLO models in Ultralytics are nn.Sequential-like (model.model)
        # We need to find the specific layer index.
        # The user mentioned SPPF, usually near the end of backbone.
        # For YOLOv8n, layer 9 is often SPPF.
        # Let's try to locate it dynamically or use the provided name.
        
        layer_found = False
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.register_forward_hook(get_activation(name))
                print(f"Hook registered on layer: {name}")
                layer_found = True
                break
        
        if not layer_found:
            print(f"Warning: Target layer {self.target_layer} not found. Available layers:")
            # For debugging, maybe print first few?
            # pass

    def forward(self, x: torch.Tensor):
        # YOLO forward
        # Ultralytics model() forward usually expects images or batch
        # But self.model is the PyTorch module.
        return self.model(x)

    def get_features(self):
        if self.target_layer in self.feature_maps:
            return self.feature_maps[self.target_layer]
        return None
