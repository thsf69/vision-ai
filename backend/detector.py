"""YOLOv8 detection engine — loads model, runs inference, returns structured detections."""

import time
import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from models import Detection, BoundingBox

logger = logging.getLogger(__name__)

# --- Class-specific color palette (HSV-derived, vivid neon colors) ---
_PALETTE_SEED = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
    "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#82E0AA",
    "#F1948A", "#85C1E9", "#76D7C4", "#F8C471", "#C39BD3",
    "#7FB3D3", "#A9DFBF", "#F9E79F", "#AED6F1", "#A8D8A8",
    "#FF9FF3", "#54A0FF", "#5F27CD", "#00D2D3", "#FF9F43",
    "#EE5A24", "#009432", "#0652DD", "#9980FA", "#833471",
    "#EA2027", "#006266", "#1289A7", "#C84B31", "#2C2C54",
    "#474787", "#AAA69D", "#FFD32A", "#1B1464", "#6F1E51",
    "#12CBC4", "#FDA7DF", "#ED4C67", "#F79F1F", "#A3CB38",
    "#1289A7", "#D980FA", "#9980FA", "#FF5E57", "#0BE881",
    "#0FBCF9", "#F53B57", "#3C40C6", "#FFC048", "#FFDD59",
    "#FF5E57", "#58B19F", "#2C3A47", "#B33771", "#1e3799",
    "#F8EFBA", "#78e08f", "#e55039", "#f5f6fa", "#dfe6e9",
    "#b2bec3", "#636e72", "#2d3436", "#6c5ce7", "#fd79a8",
    "#e17055", "#00b894", "#00cec9", "#fdcb6e", "#d63031",
    "#a29bfe", "#55efc4", "#81ecec", "#fab1a0", "#ffeaa7",
]


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color string to BGR tuple for OpenCV."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)


def get_class_color(class_id: int) -> str:
    """Return hex color string for a given class index."""
    return _PALETTE_SEED[class_id % len(_PALETTE_SEED)]


class ObjectDetector:
    """
    Wraps a YOLOv8 model for single-image and batch inference.

    Usage:
        detector = ObjectDetector("yolov8n.pt")
        detections = detector.detect(image_array, conf_threshold=0.5)
    """

    SUPPORTED_MODELS = {
        "nano": "yolov8n.pt",
        "small": "yolov8s.pt",
        "medium": "yolov8m.pt",
        "large": "yolov8l.pt",
    }

    def __init__(self, model_name: str = "nano"):
        model_path = self.SUPPORTED_MODELS.get(model_name, "yolov8n.pt")
        logger.info(f"Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        self.model_name = model_name
        self.class_names: List[str] = list(self.model.names.values())
        logger.info(f"Model loaded. Classes: {len(self.class_names)}, Device: {self._device()}")

    def _device(self) -> str:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def detect(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[Detection], float]:
        """
        Run inference on a BGR numpy image.

        Returns:
            (detections, inference_time_ms)
        """
        h, w = image.shape[:2]
        t0 = time.perf_counter()

        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
        )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        detections: List[Detection] = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append(Detection(
                    class_id=cls_id,
                    class_name=self.class_names[cls_id],
                    confidence=round(conf, 4),
                    bbox=BoundingBox(
                        x1=x1 / w,
                        y1=y1 / h,
                        x2=x2 / w,
                        y2=y2 / h,
                    ),
                    color=get_class_color(cls_id),
                ))

        return detections, round(inference_ms, 2)

    def get_model_info(self) -> dict:
        return {
            "name": self.model_name,
            "task": "object_detection",
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "input_size": 640,
            "device": self._device(),
        }
