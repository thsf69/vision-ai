"""Pydantic data models for the CV API."""

from pydantic import BaseModel, Field
from typing import List, Optional


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Top-left x coordinate (normalized 0-1)")
    y1: float = Field(..., description="Top-left y coordinate (normalized 0-1)")
    x2: float = Field(..., description="Bottom-right x coordinate (normalized 0-1)")
    y2: float = Field(..., description="Bottom-right y coordinate (normalized 0-1)")


class Detection(BaseModel):
    class_id: int = Field(..., description="Class index")
    class_name: str = Field(..., description="Human-readable class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    bbox: BoundingBox = Field(..., description="Bounding box in normalized coords")
    color: str = Field(..., description="Hex color for this class")


class DetectionResponse(BaseModel):
    detections: List[Detection] = Field(default_factory=list)
    num_detections: int
    inference_time_ms: float
    model_name: str
    image_width: int
    image_height: int
    annotated_image_b64: Optional[str] = Field(None, description="Base64 PNG of annotated image")


class ModelInfo(BaseModel):
    name: str
    task: str
    num_classes: int
    class_names: List[str]
    input_size: int
    device: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    version: str


class StreamFrame(BaseModel):
    """Sent over WebSocket per frame."""
    frame_id: int
    detections: List[Detection]
    num_detections: int
    fps: float
    inference_time_ms: float
