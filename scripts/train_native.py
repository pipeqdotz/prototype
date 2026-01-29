"""
Native Ultralytics YOLO Training Script

Phase 1: Pure detection training without KD
Uses Ultralytics' internal loss pipeline for correct label assignment and anchor matching
"""
from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Model checkpoint")
    parser.add_argument("--data", type=str, default="D:/srinithi/prototype/dataset/dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=672)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0", help="CUDA device, i.e. 0 or cpu")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="yolov8n_phase1")
    args = parser.parse_args()

    # Load model
    model = YOLO(args.model)

    # Train using native Ultralytics engine
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        
        # Recommended settings for small datasets
        patience=20,        # Early stopping patience
        save=True,          # Save checkpoints
        save_period=5,      # Save every 5 epochs
        val=True,           # Run validation
        plots=True,         # Generate plots
        
        # Augmentation (moderate for plant detection)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )

    print("\n=== Training Complete ===")
    print(f"Best weights: {results.save_dir}/weights/best.pt")

if __name__ == "__main__":
    main()
