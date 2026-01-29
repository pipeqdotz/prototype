import torch

def collate_fn(batch):
    """
    Custom collate to stack images and handle variable length targets.
    Batch is list of (image, targets, paths)
    """
    images, targets, paths = zip(*batch)
    images = torch.stack(images, dim=0)
    
    # Adjust target batch indices
    new_targets = []
    for i, target in enumerate(targets):
        if target is not None and target.shape[0] > 0:
            t = target.clone()
            t[:, 0] = i # Set batch index (0th column is batch index for YOLO loss)
            new_targets.append(t)
    
    if new_targets:
        targets = torch.cat(new_targets, dim=0)
    else:
        # Create empty tensor with 6 columns (batch_idx, cls, x, y, w, h)
        targets = torch.zeros((0, 6))
        
    return images, targets, paths
