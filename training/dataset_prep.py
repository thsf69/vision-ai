"""
Dataset Preparation Utility
===========================
Converts common dataset formats to YOLO format and generates a data.yaml.

Supported input formats:
  - COCO JSON annotations
  - Flat directory of images (for inference / demo mode)

Usage:
    # Convert COCO → YOLO
    python dataset_prep.py --format coco --ann annotations.json --images ./images --out ./dataset

    # Generate data.yaml from an existing YOLO dataset
    python dataset_prep.py --format yolo --dataset ./dataset --classes cat dog person
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dataset_prep")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dataset preparation for YOLOv8 training")
    p.add_argument("--format",  choices=["coco", "yolo"], required=True)
    p.add_argument("--ann",     type=str, default=None,      help="COCO annotation JSON (coco mode)")
    p.add_argument("--images",  type=str, default=None,      help="Source images directory")
    p.add_argument("--dataset", type=str, default=None,      help="Existing YOLO dataset root (yolo mode)")
    p.add_argument("--out",     type=str, default="./dataset", help="Output directory")
    p.add_argument("--classes", nargs="+", default=None,      help="Class names (yolo mode)")
    p.add_argument("--val-split", type=float, default=0.1,   help="Validation split ratio (0–1)")
    return p.parse_args()


# ── COCO → YOLO conversion ────────────────────────────────────────────────────

def coco_to_yolo(ann_path: str, images_dir: str, out_dir: str, val_split: float) -> None:
    ann_path   = Path(ann_path)
    images_dir = Path(images_dir)
    out_dir    = Path(out_dir)

    with open(ann_path) as f:
        coco = json.load(f)

    categories = {c["id"]: (i, c["name"]) for i, c in enumerate(coco["categories"])}
    id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
    id_to_size = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}

    # Group annotations by image
    ann_by_img: dict[int, list] = {}
    for ann in coco["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    image_ids = list(id_to_file.keys())
    split_idx = int(len(image_ids) * (1 - val_split))
    splits = {"train": image_ids[:split_idx], "val": image_ids[split_idx:]}

    class_names = [v[1] for v in sorted(categories.values(), key=lambda x: x[0])]

    for split, ids in splits.items():
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        for img_id in ids:
            filename = id_to_file[img_id]
            W, H = id_to_size[img_id]
            src = images_dir / filename

            if src.exists():
                shutil.copy(src, out_dir / "images" / split / filename)

            # Convert annotations
            lines = []
            for ann in ann_by_img.get(img_id, []):
                cls_idx = categories[ann["category_id"]][0]
                x, y, w, h = ann["bbox"]  # COCO: top-left x,y,w,h (pixels)
                cx = (x + w / 2) / W
                cy = (y + h / 2) / H
                nw = w / W
                nh = h / H
                lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            stem = Path(filename).stem
            label_file = out_dir / "labels" / split / f"{stem}.txt"
            label_file.write_text("\n".join(lines))

    write_yaml(out_dir, class_names)
    logger.info(f"✓ Converted {len(image_ids)} images → {out_dir}")


# ── YOLO mode ─────────────────────────────────────────────────────────────────

def yolo_mode(dataset_dir: str, class_names: list, out_dir: str) -> None:
    ds = Path(dataset_dir)
    out = Path(out_dir)
    if ds != out:
        shutil.copytree(ds, out, dirs_exist_ok=True)
    write_yaml(out, class_names or [])
    logger.info(f"✓ data.yaml written to {out}")


# ── Write data.yaml ───────────────────────────────────────────────────────────

def write_yaml(out_dir: Path, class_names: list) -> None:
    data = {
        "path":  str(out_dir.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(class_names),
        "names": class_names,
    }
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    logger.info(f"data.yaml → {yaml_path}")
    logger.info(f"Classes ({len(class_names)}): {class_names}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    if args.format == "coco":
        if not args.ann or not args.images:
            raise ValueError("--ann and --images are required for COCO format")
        coco_to_yolo(args.ann, args.images, args.out, args.val_split)
    else:
        if not args.dataset:
            raise ValueError("--dataset is required for YOLO format")
        yolo_mode(args.dataset, args.classes, args.out)


if __name__ == "__main__":
    main()
