import torch
import torch.nn as nn
import timm

class DINOv2Teacher(nn.Module):
    def __init__(self, model_name='vit_large_patch14_dinov2', freeze=True):
        super().__init__()
        # Load DINOv2 model from timm
        # dynamic_img_size=True allows handling variable input sizes
        print(f"Loading Teacher Model: {model_name}...")
        self.model = timm.create_model(
            model_name, 
            pretrained=True, 
            num_classes=0, 
            dynamic_img_size=True
        )
        self.model.eval()
        
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            # forward_features returns the sequence of tokens including CLS token
            # Shape: [B, N, C] where N = H*W/P^2 + 1 (CLS)
            feats = self.model.forward_features(x)
            
            # Remove CLS token (usually index 0 or last depending on model, commonly 0 for ViT)
            # DINOv2 (ViT) usually has CLS at index 0? Let's check or assume standard ViT.
            # timm ViT: x = self.patch_embed(x); x = self._pos_embed(x); ...
            # forward_features usually returns pure sequence.
            
            # Check if it has CLS token. 
            # If num_classes=0, it might just return patches?
            # Standard ViT output is (B, L, C).
            pass
            
            # Reconstruct spatial map
            # We need to know the patch size and grid size to reshape.
            # We can infer from x shape.
            
            B, L, C = feats.shape
            
            # Assume local tokens only? 
            # If CLS token is present, L = H*W + 1.
            # If register tokens are present (DINOv2 often has 4 registers), L = H*W + 1 + 4?
            # Standard DINOv2 pretrained on timm:
            # vit_large_patch14_dinov2
            
            # Let's rely on patch_embed info if possible, or infer.
            patch_size = 14
            
            # Remove CLS / Register tokens
            # DINOv2 often has 1 CLS token and 4 registers if using the register variant. 
            # But the standard 'vit_large_patch14_dinov2' usually just has 1 CLS token.
            
            # Let's simple heuristic: remove first token (CLS)
            # This is standard for vanilla ViT.
            patch_tokens = feats[:, 1:, :] # [B, H*W, C]
            
            # Reshape to [B, C, H, W]
            # Height and Width?
            # L_patch = H_img/14 * W_img/14
            # We assume square or infer aspect ratio? 
            # x is input image [B, 3, H_img, W_img]
            
            # However, we don't have access to H_img, W_img here easily unless we pass it.
            # Better to infer from L_patch assuming square or calculate from L.
            
            # Let's assume the user uses images divisible by 14 and we need to reshape.
            # Sqrt(L_patch) might be integer if square.
            
            n_patches = patch_tokens.shape[1]
            h_w = int(n_patches**0.5)
            
            # If not square, this fails. 
            # To support non-square, we should pass original shape or use 'forward_intermediate' if available.
            # But timm forward_features is standard.
            
            # For robustness with rectangular images:
            # We must know the grid size.
            # The model knows its patch size.
            patch_size = self.model.patch_embed.patch_size[0]
            
            # We can get H, W from input x if we modify forward signature, 
            # but x is passed in.
            H, W = x.shape[-2:]
            h_grid = H // patch_size
            w_grid = W // patch_size
            
            # Sanity check
            if h_grid * w_grid != n_patches:
                 # Start removing from front until matches? 
                 # DINOv2 might have registers.
                 # 1 CLS + 4 REG = 5 tokens.
                 extra_tokens = feats.shape[1] - (h_grid * w_grid)
                 if extra_tokens > 0:
                     patch_tokens = feats[:, extra_tokens:, :]
                 else:
                     # This shouldn't happen unless undercounting
                     pass

            # Reshape: [B, H*W, C] -> [B, H, W, C] -> [B, C, H, W]
            patch_tokens = patch_tokens.reshape(B, h_grid, w_grid, C).permute(0, 3, 1, 2)
            
        return patch_tokens
