import logging
import os
import wandb

class Logger:
    def __init__(self, log_dir, use_wandb=False, config=None):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.use_wandb = use_wandb
        
        # Setup logging to console and file
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(os.path.join(log_dir, "train.log")),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        if use_wandb:
            wandb.init(
                project=config.get('logging', {}).get('project', 'yolo-dino'),
                name=config.get('logging', {}).get('name', 'experiment'),
                config=config,
                dir=log_dir
            )

    def log(self, msg):
        self.logger.info(msg)

    def log_metrics(self, metrics, step=None):
        if self.use_wandb:
            wandb.log(metrics, step=step)
        
        # Also log to text (simplified)
        log_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.logger.info(f"Step {step}: {log_str}")

    def close(self):
        if self.use_wandb:
            wandb.finish()
