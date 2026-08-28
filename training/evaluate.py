"""
Model Evaluation Script
=======================
Evaluate a YOLOv8 model and output metrics, confusion matrix, and PR curves.

Usage:
    python evaluate.py --model runs/train/exp/weights/best.pt --data data.yaml
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluator")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a YOLOv8 model")
    p.add_argument("--model", type=str, required=True,        help="Path to .pt model weights")
    p.add_argument("--data",  type=str, required=True,        help="Path to data.yaml")
    p.add_argument("--imgsz", type=int, default=640,          help="Inference image size")
    p.add_argument("--conf",  type=float, default=0.001,      help="Confidence threshold (low for mAP)")
    p.add_argument("--iou",   type=float, default=0.6,        help="NMS IoU threshold")
    p.add_argument("--split", type=str, default="val",        help="Dataset split: val | test")
    p.add_argument("--save",  type=str, default="eval_results.json", help="Output JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    logger.info(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    logger.info(f"Running evaluation on '{args.split}' split…")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        split=args.split,
        plots=True,
        save_json=True,
        verbose=True,
    )

    results = {
        "model": str(model_path),
        "data":  args.data,
        "split": args.split,
        "map50":     round(float(metrics.box.map50), 6),
        "map50_95":  round(float(metrics.box.map),   6),
        "precision": round(float(metrics.box.mp),    6),
        "recall":    round(float(metrics.box.mr),    6),
        "per_class": {},
    }

    class_names = list(model.names.values())
    if metrics.box.ap_class_index is not None:
        for i, cls_idx in enumerate(metrics.box.ap_class_index):
            name = class_names[cls_idx]
            results["per_class"][name] = {
                "ap50":      round(float(metrics.box.ap50[i]),  6),
                "ap50_95":   round(float(metrics.box.ap[i]),    6),
            }

    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("📊 Evaluation Results")
    print(f"   mAP@50:    {results['map50']:.4f}")
    print(f"   mAP@50:95: {results['map50_95']:.4f}")
    print(f"   Precision: {results['precision']:.4f}")
    print(f"   Recall:    {results['recall']:.4f}")
    if results["per_class"]:
        print("\n   Per-class AP@50:")
        for cls, vals in results["per_class"].items():
            print(f"     {cls:<20} {vals['ap50']:.4f}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    out = Path(args.save)
    out.write_text(json.dumps(results, indent=2))
    logger.info(f"Results saved to {out}")


if __name__ == "__main__":
    main()
