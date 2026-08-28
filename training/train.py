"""
YOLOv8 Fine-Tuning Script
=========================
Fine-tune a YOLOv8 model on a custom dataset using the Ultralytics API.

Usage:
    python train.py --data path/to/data.yaml --model yolov8n.pt --epochs 50

Dataset format (YOLO):
    dataset/
    ├── images/train/   ← .jpg or .png images
    ├── images/val/
    ├── labels/train/   ← .txt label files (class cx cy w h, normalized)
    ├── labels/val/
    └── data.yaml       ← class names + paths

data.yaml format:
    path: ./dataset
    train: images/train
    val: images/val
    nc: 2
    names: ['cat', 'dog']
"""

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("trainer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 on a custom dataset")
    p.add_argument("--data",       type=str, required=True,        help="Path to data.yaml")
    p.add_argument("--model",      type=str, default="yolov8n.pt", help="Base model (e.g. yolov8n.pt)")
    p.add_argument("--epochs",     type=int, default=50,           help="Number of training epochs")
    p.add_argument("--imgsz",      type=int, default=640,          help="Training image size")
    p.add_argument("--batch",      type=int, default=16,           help="Batch size")
    p.add_argument("--lr",         type=float, default=0.01,       help="Initial learning rate")
    p.add_argument("--project",    type=str, default="runs/train", help="Output directory")
    p.add_argument("--name",       type=str, default="exp",        help="Experiment name")
    p.add_argument("--device",     type=str, default="",           help="Device: '' (auto), 'cpu', '0', '0,1'")
    p.add_argument("--patience",   type=int, default=15,           help="Early stopping patience")
    p.add_argument("--workers",    type=int, default=4,            help="DataLoader workers")
    p.add_argument("--cache",      action="store_true",            help="Cache images in RAM")
    p.add_argument("--augment",    action="store_true",            help="Enable test-time augmentation")
    p.add_argument("--resume",     type=str, default=None,         help="Resume from checkpoint .pt path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    logger.info(f"Loading model: {args.model}")
    model = YOLO(args.model if not args.resume else args.resume)

    logger.info(f"Starting training for {args.epochs} epochs…")
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        project=args.project,
        name=args.name,
        device=args.device if args.device else None,
        patience=args.patience,
        workers=args.workers,
        cache=args.cache,
        augment=args.augment,
        resume=bool(args.resume),
        plots=True,
        save=True,
        exist_ok=True,
        verbose=True,
    )

    logger.info("Training complete!")
    logger.info(f"Best weights saved to: {results.save_dir}/weights/best.pt")

    # Quick validation
    logger.info("Running validation on best weights…")
    best = Path(results.save_dir) / "weights" / "best.pt"
    val_model = YOLO(str(best))
    metrics = val_model.val(data=str(data_path), imgsz=args.imgsz, verbose=True)

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("📊 Validation Results")
    print(f"   mAP@50:    {metrics.box.map50:.4f}")
    print(f"   mAP@50:95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall:    {metrics.box.mr:.4f}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")


if __name__ == "__main__":
    main()
