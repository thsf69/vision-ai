"""Image processing utilities: drawing, encoding, decoding."""

import base64
import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

from models import Detection


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert #RRGGBB to (B, G, R) tuple for OpenCV."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def draw_detections(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """
    Draw bounding boxes and labels on a BGR image.
    Returns annotated BGR image.
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]

    for det in detections:
        bbox = det.bbox
        x1 = int(bbox.x1 * w)
        y1 = int(bbox.y1 * h)
        x2 = int(bbox.x2 * w)
        y2 = int(bbox.y2 * h)
        color = hex_to_bgr(det.color)

        # Draw filled rectangle for label background
        label = f"{det.class_name} {det.confidence:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.75, w / 1200))
        thickness = max(1, int(w / 600))

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y1 = max(y1, text_h + baseline + 6)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness + 1)

        # Label pill background
        cv2.rectangle(
            annotated,
            (x1, label_y1 - text_h - baseline - 6),
            (x1 + text_w + 8, label_y1),
            color,
            cv2.FILLED,
        )

        # Label text
        lum = 0.299 * int(det.color[1:3], 16) + 0.587 * int(det.color[3:5], 16) + 0.114 * int(det.color[5:7], 16)
        text_color = (0, 0, 0) if lum > 128 else (255, 255, 255)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y1 - baseline - 2),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) to OpenCV BGR array."""
    return cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv2_to_pil(bgr_image: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR array to PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))


def image_to_b64(image: np.ndarray) -> str:
    """Encode BGR OpenCV image to base64 PNG string."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Failed to encode image to PNG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def b64_to_image(b64_str: str) -> np.ndarray:
    """Decode base64 PNG string to BGR OpenCV image."""
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes to BGR OpenCV image."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes — unsupported format or corrupt data.")
    return img
