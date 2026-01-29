import torch
from torch.utils.data import Dataset
import os
import json
import urllib.parse
from PIL import Image
from .transforms import BaseTransforms

class DetectionDataset(Dataset):
    def __init__(self, img_dir, json_file=None, img_data=None, img_to_anns=None, transform=None):
        self.img_dir = img_dir
        self.transform = transform if transform else BaseTransforms()
        
        self.img_data = img_data if img_data is not None else []
        self.img_to_anns = img_to_anns if img_to_anns is not None else {}

        if json_file and img_data is None:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            self.img_data = data.get('images', [])
            
            # Index annotations by image_id
            if 'annotations' in data:
                for ann in data['annotations']:
                    img_id = ann['image_id']
                    if img_id not in self.img_to_anns:
                        self.img_to_anns[img_id] = []
                    self.img_to_anns[img_id].append(ann)
        
    def __len__(self):
        return len(self.img_data)

    def __getitem__(self, idx):
        img_info = self.img_data[idx]
        img_id = img_info['id']
        
        # Robust path handling
        raw_fname = img_info.get('file_name', '')
        decoded_name = urllib.parse.unquote(raw_fname)
        basename = os.path.basename(decoded_name.replace('\\', '/')) 
        img_path = os.path.join(self.img_dir, basename)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Fallback or strict failure? 
            # In production, we might want to log this and skip, but strict is safer for debugging.
             raise FileNotFoundError(f"Image not found: {img_path}")

        orig_w, orig_h = image.size

        # Apply transforms
        image, _ = self.transform(image, None)

        # Process Targets
        targets = torch.zeros((0, 6)) # [batch_idx, cls, x, y, w, h]
        anns = self.img_to_anns.get(img_id, [])
        
        if anns:
            labels = []
            for ann in anns:
                cat_id = int(ann['category_id']) - 1 # Ensure zero-based if dataset starts at 1
                if cat_id < 0: cat_id = 0 # Safety for 0-based datasets
                
                bbox = ann['bbox'] # [x, y, w, h] (COCO top-left)
                
                gx, gy, gw, gh = bbox
                
                # Convert to center-x, center-y
                cx = gx + gw / 2
                cy = gy + gh / 2
                
                # Normalize (Against original size, then resized directly in transform)
                cx /= orig_w
                cy /= orig_h
                gw /= orig_w
                gh /= orig_h
                
                labels.append([0, cat_id, cx, cy, gw, gh]) # 0 is placeholder for batch_idx

            if labels:
                targets = torch.tensor(labels)
                
                # SANITIZE: Clamp to [0, 1] to ensure stability
                targets[:, 2:] = torch.clamp(targets[:, 2:], 0.0, 1.0)
                
                # Validate types
                targets[:, 1] = targets[:, 1].long()
                
    
        return image, targets, img_path
