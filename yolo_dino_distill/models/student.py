import torch
import torch.nn as nn
from ultralytics import YOLO
import inspect

class YOLOStudent(nn.Module):
    def __init__(self, ckpt='yolov8n.pt', hook_layer='model.model.4'):
        super().__init__()
        # Load YOLO model
        print(f"Loading Student Model: {ckpt}...")
        self.yolo = YOLO(ckpt)
        self.model = self.yolo.model
        
        self.features = None
        self.hook_layer = hook_layer
        
        # Register hook
        self._register_hook()

    def _register_hook(self):
        found = False
        for name, m in self.model.named_modules():
            # Adjust mapping if needed. 
            # recursive search. 
            # Common layers: 'model.2', 'model.4', 'model.8' (Backbone stages)
            if name == self.hook_layer:
                m.register_forward_hook(self._hook)
                found = True
                print(f"Hook registered at {name}")
                break
        
        if not found:
            print(f"WARNING: Hook layer {self.hook_layer} not found. Available layers:")
            # for name, _ in self.model.named_modules():
            #     print(name)
    
    def _hook(self, m, i, o):
        # We want the output features
        self.features = o

    def train(self, mode=True):
        """
        Custom train method to handle ultralytics.nn.tasks.DetectionModel's overridden train method
        which expects 'trainer' argument, breaking standard nn.Module behavior.
        """
        self.training = mode
        
        # Handle self.model specifically
        try:
            sig = inspect.signature(self.model.train)
            if 'trainer' in sig.parameters:
                # Bad train method found. Bypass it.
                self.model.training = mode
                for module in self.model.children():
                    module.train(mode)
            else:
                self.model.train(mode)
        except Exception:
             # Fallback
             self.model.train(mode)
             
    def forward(self, x):
        # YOLO forward
        # x: [B, 3, H, W]
        # output: standard YOLO output (predictions)
        # We rely on the hook to capture features during this pass
        
        preds = self.model(x)
        return preds, self.features
