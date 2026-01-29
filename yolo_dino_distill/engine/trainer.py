import torch
from tqdm import tqdm

class Trainer:
    def __init__(self, cfg, student, teacher, adapter, train_loader, optimizer, loss_fn, device, logger, scheduler=None):
        self.cfg = cfg
        self.student = student
        self.teacher = teacher
        self.adapter = adapter
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.logger = logger
        self.scheduler = scheduler
        
        # Move models to device
        self.student.to(device)
        self.teacher.to(device)
        self.adapter.to(device)

    def train_epoch(self, epoch):
        self.student.train()
        self.adapter.train()
        self.teacher.eval() # Always eval
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.cfg['epochs']}")
        total_loss = 0
        total_det = 0
        total_distill = 0
        
        # Calculate alpha for this epoch
        alpha = self._get_alpha(epoch)
        
        for batch_i, (images, targets, paths) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward Student
            preds, s_feat = self.student(images)
            
            # Forward Teacher
            with torch.no_grad():
                t_feat = self.teacher(images)
            
            # Adapt Student Features
            s_feat_adapted = self.adapter(s_feat)
            
            # Compute Loss
            # Compute Loss
            loss, det_loss, distill_loss, _ = self.loss_fn(preds, targets, s_feat_adapted, t_feat, alpha)
            
            # Ensure scalar for backward
            if loss.dim() > 0:
                loss = loss.mean()
            if det_loss.dim() > 0:
                det_loss = det_loss.mean()
            if distill_loss.dim() > 0:
                distill_loss = distill_loss.mean()

            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Logging
            total_loss += loss.item()
            total_det += det_loss.item()
            total_distill += distill_loss.item()
            
            if batch_i % 10 == 0:
                pbar.set_postfix({
                    'loss': loss.item(), 
                    'det': det_loss.item(), 
                    'kd': distill_loss.item(),
                    'alpha': alpha
                })
        
        avg_loss = total_loss / len(self.train_loader)
        self.logger.log_metrics({
            'train/loss': avg_loss,
            'train/box_loss': total_det / len(self.train_loader), # det_loss is primarily box related in combined loss view
            'train/kd_loss': total_distill / len(self.train_loader),
            'train/kd_alpha': alpha,
            'epoch': epoch
        }, step=epoch)
        
        if self.scheduler:
            self.scheduler.step()
            
        return {
            'box_loss': total_det / len(self.train_loader),
            'kd_loss': total_distill / len(self.train_loader),
            'kd_alpha': alpha
        }

    def _get_alpha(self, epoch):
        kd_cfg = self.cfg.get('kd', {})
        start_alpha = kd_cfg.get('start_alpha', 0.4)
        end_alpha = kd_cfg.get('end_alpha', 0.0)
        decay_epoch = kd_cfg.get('decay_epoch', 25)
        
        if epoch >= decay_epoch:
            return end_alpha
        
        # Linear decay from start to end over decay_epoch
        # Progress from 0 to 1
        progress = epoch / decay_epoch
        alpha = start_alpha + (end_alpha - start_alpha) * progress
        return max(0.0, alpha)
