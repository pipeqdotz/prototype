# YOLOv8 x DINOv2 Knowledge Distillation

A production-grade, research-quality, scalable architecture for Knowledge Distillation from DINOv2 (Teacher) to YOLOv8 (Student).

## Architecture

- **Student**: YOLOv8 (e.g., yolov8n.pt)
- **Teacher**: DINOv2 (e.g., vit_large_patch14_dinov2)
- **Loss**: Combined Detection Loss + Feature Distillation Loss (MSE)
- **Distillation**: Feature-based, with learnable Adapter if needed, or direct interpolation.

## Directory Structure

- `configs/`: Configuration files (YAML)
- `data/`: Dataset, Transforms, Collate
- `models/`: Student, Teacher, Adapter
- `losses/`: Detection, Distillation, Combined
- `engine/`: Trainer, Validator
- `utils/`: Logger, Metrics, Checkpoint, Seed
- `scripts/`: Training script

## Usage

1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Train:
   ```bash
   python scripts/train.py --config configs/default.yaml
   ```

## Design Principles

- **Decoupled KD**: Distillation logic is separate from detection logic.
- **Backbone-only distillation**: Student learns generic features from DINOv2.
- **Config-driven**: All hyperparameters are in YAML files.
