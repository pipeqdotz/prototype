import torch
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
from torchvision import transforms
import glob

class CustomDataset(Dataset):
    """
    A basic dataset for object detection images.
    Note: For a production YOLO pipeline, we'd strictly parse labels (txt/xml).
    Here we implement the image loading and resizing logic as requested.
    We assume a 'images' and 'labels' folder structure compatible with YOLO logic,
    but for the 'train.py' demo we primarily need sure image loading works.
    
    If 'labels_dir' is None, it acts as an inference/unlabeled dataset (for DINO).
    But for Distillation, we need both.
    """
    def __init__(self, img_dir, json_file=None, img_data=None, img_to_anns=None, img_size=640, transform=None):
        self.img_dir = img_dir
        self.json_file = json_file
        self.img_size = img_size
        self.transform = transform
        
        self.img_data = img_data if img_data is not None else []
        self.img_to_anns = img_to_anns if img_to_anns is not None else {}

        if json_file and img_data is None:
            import json
            import urllib.parse
            
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            self.img_data = data.get('images', [])
            self.categories = {c['id']: c['name'] for c in data.get('categories', [])}
            
            # Index annotations by image_id
            if 'annotations' in data:
                for ann in data['annotations']:
                    img_id = ann['image_id']
                    if img_id not in self.img_to_anns:
                        self.img_to_anns[img_id] = []
                    self.img_to_anns[img_id].append(ann)
        elif img_data is None: # No JSON, no override
             # Fallback for inference-only without JSON (not primary use case here)
             self.img_files = sorted(glob.glob(os.path.join(img_dir, '*.*')))
             self.img_files = [f for f in self.img_files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
             # Create dummy img_data
             self.img_data = [{'id': i, 'file_name': os.path.basename(f)} for i, f in enumerate(self.img_files)]

        # Basic transform if none provided
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ])
            
    def __len__(self):
        return len(self.img_data)

    def __getitem__(self, idx):
        img_info = self.img_data[idx]
        img_id = img_info['id']
        
        # Handle filename mismatch: "images\\...%5Cfilename.jpg" -> "filename.jpg"
        raw_fname = img_info.get('file_name', '')
        # Simple heuristic: take the basename. If URL encoded, decode might contain path separators, so take basename LAST.
        # But here the JSON has %5C which is backslash.
        # Example: images\182f...%5CRENAMED_COMBINED_ANNOTATABLE%5CARINTN280001.jpg
        # Decoded: images\182f...\RENAMED_COMBINED_ANNOTATABLE\ARINTN280001.jpg
        
        # Robust approach: 
        # 1. URL decode
        # 2. Split by path separators and take last component
        import urllib.parse
        decoded_name = urllib.parse.unquote(raw_fname)
        basename = os.path.basename(decoded_name.replace('\\', '/')) 
        
        img_path = os.path.join(self.img_dir, basename)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
             # If exact match fails, try listing dir (expensive) or just fail gracefully?
             # For now, let's assume the heuristic works. 
             # If fails, we might create a dummy image to avoid crashing training?
             # Better to crash so user knows path is wrong.
             print(f"Warning: Image not found at {img_path}")
             # Return a dummy tensor or raise
             raise FileNotFoundError(f"Image not found: {img_path}")

        if self.transform:
            image_tensor = self.transform(image)
        
        targets = torch.zeros((0, 6)) # [idx, cls, x, y, w, h]
        
        anns = self.img_to_anns.get(img_id, [])
        if anns:
            labels = []
            orig_w, orig_h = image.size
            
            for ann in anns:
                cat_id = ann['category_id']
                bbox = ann['bbox'] # [x, y, w, h] (COCO format: top-left x, y, w, h)
                
                # Convert to normalized xywh (center-x, center-y, w, h)
                gx, gy, gw, gh = bbox
                
                # Center coordinates
                cx = gx + gw / 2
                cy = gy + gh / 2
                
                # Normalize
                cx /= orig_w
                cy /= orig_h
                gw /= orig_w
                gh /= orig_h
                
                labels.append([0, cat_id, cx, cy, gw, gh]) # 0 is placeholder for batch_idx

            if labels:
                targets = torch.tensor(labels)
                # Validation check for normalization (run once or if debug)
                if targets[:, 2:].max() > 1.0 or targets[:, 2:].min() < 0.0:
                    print(f"WARNING: Targets out of range [0, 1] for image {img_id}: {targets}")
                # Check for vanishing targets (double normalization?)
                if targets[:, 2:].max() < 0.01:
                     print(f"WARNING: Targets seemingly too small for image {img_id}: {targets}")

        return image_tensor, targets, img_path

def collate_fn(batch):
    """
    Custom collate to stack images and handle variable length targets.
    """
    images, targets, paths = zip(*batch)
    images = torch.stack(images, dim=0)
    
    # Adjust target batch indices
    new_targets = []
    for i, target in enumerate(targets):
        if target.shape[0] > 0:
            t = target.clone()
            t[:, 0] = i # Set batch index
            new_targets.append(t)
    
    if new_targets:
        targets = torch.cat(new_targets, dim=0)
    else:
        targets = torch.zeros((0, 6))
        
    return images, targets, paths

def create_dataloaders(img_dir, json_file=None, batch_size=16, img_size=640, num_workers=4, val_split=0.1):
    import json
    import random
    
    img_data = []
    img_to_anns = {}
    
    if json_file:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        img_data = data.get('images', [])
        # Index annotations
        if 'annotations' in data:
            for ann in data['annotations']:
                img_id = ann['image_id']
                if img_id not in img_to_anns:
                    img_to_anns[img_id] = []
                img_to_anns[img_id].append(ann)
    else:
        # Fallback (no splitting logic implemented for folder-only for now)
        pass 

    # Shuffle and Split
    random.shuffle(img_data)
    split_idx = int(len(img_data) * (1 - val_split))
    
    train_imgs = img_data[:split_idx]
    val_imgs = img_data[split_idx:]
    
    print(f"Dataset Split: Train={len(train_imgs)}, Val={len(val_imgs)}")
    
    train_dataset = CustomDataset(img_dir, img_data=train_imgs, img_to_anns=img_to_anns, img_size=img_size)
    val_dataset = CustomDataset(img_dir, img_data=val_imgs, img_to_anns=img_to_anns, img_size=img_size)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader
