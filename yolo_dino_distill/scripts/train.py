import argparse
import yaml
import torch
import sys
import os
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from torch.utils.data import DataLoader

from yolo_dino_distill.data.dataset import DetectionDataset
from yolo_dino_distill.data.collate import collate_fn
from yolo_dino_distill.data.transforms import TrainTransforms, BaseTransforms

from yolo_dino_distill.models.student import YOLOStudent
from yolo_dino_distill.models.teacher import DINOv2Teacher
from yolo_dino_distill.models.adapter import Adapter

from yolo_dino_distill.losses.detection import DetectionLoss
from yolo_dino_distill.losses.distillation import FeatureDistillLoss
from yolo_dino_distill.losses.combined import CombinedLoss

from yolo_dino_distill.engine.trainer import Trainer
from yolo_dino_distill.engine.validator import Validator

from yolo_dino_distill.utils.logger import Logger
from yolo_dino_distill.utils.seed import set_seed
from yolo_dino_distill.utils.checkpoint import CheckpointManager


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="yolo_dino_distill/configs/default.yaml")
    parser.add_argument("--kd-config", type=str, default="yolo_dino_distill/configs/kd_schedule.yaml")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    kd_cfg = load_config(args.kd_config)
    cfg["kd"] = kd_cfg["kd"]

    device = args.device if args.device else cfg.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    set_seed(cfg.get("seed", 42))

    logger = Logger(
        log_dir=os.path.join(cfg["logging"]["save_dir"], cfg["logging"]["name"]),
        use_wandb=False,
        config=cfg,
    )

    img_dir = cfg["data"]["img_dir"]
    json_file = cfg["data"]["ann_file"]

    full_dataset = DetectionDataset(
        img_dir,
        json_file=json_file,
        transform=TrainTransforms(cfg["data"]["img_size"]),
    )

    val_size = int(len(full_dataset) * 0.1)
    img_data = full_dataset.img_data
    random.shuffle(img_data)

    val_data = img_data[:val_size]
    train_data = img_data[val_size:]

    train_ds = DetectionDataset(
        img_dir,
        img_data=train_data,
        img_to_anns=full_dataset.img_to_anns,
        transform=TrainTransforms(cfg["data"]["img_size"]),
    )

    val_ds = DetectionDataset(
        img_dir,
        img_data=val_data,
        img_to_anns=full_dataset.img_to_anns,
        transform=BaseTransforms(cfg["data"]["img_size"]),
    )

    if args.dry_run:
        train_ds.img_data = train_ds.img_data[:16]
        val_ds.img_data = val_ds.img_data[:16]

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"].get("workers", 0),
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"].get("workers", 0),
        collate_fn=collate_fn,
    )

    # Models
    student = YOLOStudent(
        ckpt=cfg["student"]["model"],
        hook_layer=cfg["student"]["feature_layer"],  # MUST be model.4
    )

    teacher = DINOv2Teacher(
        model_name=cfg["teacher"]["model"],
        freeze=cfg["teacher"].get("freeze", True),
    )

    student.to(device)
    teacher.to(device)

    dummy = torch.randn(1, 3, cfg["data"]["img_size"], cfg["data"]["img_size"]).to(device)
    with torch.no_grad():
        _, s_feat = student(dummy)
        t_feat = teacher(dummy)

    adapter = Adapter(in_c=s_feat.shape[1], out_c=t_feat.shape[1]).to(device)

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(adapter.parameters()),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )

    det_loss_fn = DetectionLoss(student.model)
    distill_loss_fn = FeatureDistillLoss(normalize=cfg["kd"]["normalize_features"])
    loss_fn = CombinedLoss(det_loss_fn, distill_loss_fn)

    ckpt_manager = CheckpointManager(
        os.path.join(cfg["logging"]["save_dir"], cfg["logging"]["name"])
    )

    trainer = Trainer(
        cfg=cfg,
        student=student,
        teacher=teacher,
        adapter=adapter,
        train_loader=train_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        logger=logger,
    )

    validator = Validator(
        cfg=cfg,
        model=student,
        val_loader=val_loader,
        device=device,
        det_loss_fn=det_loss_fn,
        logger=logger,
    )

    best_map = 0.0

    for epoch in range(cfg["epochs"]):
        train_metrics = trainer.train_epoch(epoch)
        val_metrics = validator.validate(epoch)

        
        print(
            f"Epoch {epoch+1}/{cfg['epochs']} | "
            f"mAP50={val_metrics['map50']:.4f} | "
            f"Recall={val_metrics['recall']:.4f} | "
            f"Precision={val_metrics['precision']:.4f} | "
            f"BoxLoss={val_metrics['box_loss']:.3f}"
        )

        if val_metrics["map50"] > best_map:
            best_map = val_metrics["map50"]
            ckpt_manager.save(
                student,
                optimizer,
                epoch,
                val_metrics,
                is_best=True,
            )


if __name__ == "__main__":
    main()
