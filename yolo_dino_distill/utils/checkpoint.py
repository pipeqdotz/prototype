import torch
import os

class CheckpointManager:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.best_map = -1.0

    def save(self, model, optimizer, epoch, metrics, is_best=False):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
        }
        
        # Save last
        last_path = os.path.join(self.save_dir, 'last.pt')
        torch.save(ckpt, last_path)
        
        # Save best
        if is_best:
            best_path = os.path.join(self.save_dir, 'best.pt')
            torch.save(ckpt, best_path)
            print(f"Saved new best model with mAP: {metrics.get('map50', 0):.4f}")

    def load(self, ckpt_path, model, optimizer=None):
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint {ckpt_path} not found.")
            return
            
        print(f"Loading checkpoint from {ckpt_path}...")
        checkpoint = torch.load(ckpt_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint.get('epoch', 0), checkpoint.get('metrics', {})
