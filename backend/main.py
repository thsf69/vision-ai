"""
FastAPI backend for the Real-Time Object Detection System.

Endpoints:
  GET  /health              — Liveness check
  GET  /model/info          — Loaded model metadata
  POST /detect              — Upload image → JSON detections + annotated image
  WS   /ws/stream           — WebSocket real-time frame streaming
"""

import asyncio
import base64
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from detector import ObjectDetector
from models import DetectionResponse, HealthResponse, ModelInfo, StreamFrame
from utils import bytes_to_cv2, draw_detections, image_to_b64, b64_to_image

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vision_api")

# ─── Global state ─────────────────────────────────────────────────────────────
detectors: dict[str, ObjectDetector] = {}
DEFAULT_MODEL = "nano"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    logger.info("Loading default model (yolov8n)…")
    detectors["nano"] = ObjectDetector("nano")
    logger.info("Model ready ✓")
    yield
    detectors.clear()
    logger.info("Models unloaded.")


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Real-Time Object Detection API",
    description="YOLOv8-powered object detection via REST and WebSocket",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_detector(model: str = DEFAULT_MODEL) -> ObjectDetector:
    if model not in detectors:
        logger.info(f"Lazy-loading model: {model}")
        detectors[model] = ObjectDetector(model)
    return detectors[model]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Liveness check — confirms API and model are ready."""
    det = detectors.get(DEFAULT_MODEL)
    return HealthResponse(
        status="ok",
        model_loaded=det is not None,
        device=det.get_model_info()["device"] if det else "unknown",
        version="1.0.0",
    )


@app.get("/model/info", response_model=ModelInfo, tags=["System"])
async def model_info(model: str = DEFAULT_MODEL):
    """Return metadata about the loaded model."""
    detector = get_detector(model)
    info = detector.get_model_info()
    return ModelInfo(**info)


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_image(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, BMP)"),
    conf_threshold: float = Form(0.35, ge=0.01, le=0.99, description="Confidence threshold"),
    iou_threshold: float = Form(0.45, ge=0.01, le=0.99, description="NMS IoU threshold"),
    model: str = Form(DEFAULT_MODEL, description="Model size: nano | small | medium | large"),
    return_image: bool = Form(True, description="Whether to include annotated image in response"),
):
    """
    Upload an image and receive structured detection results.

    Returns bounding boxes (normalized), class labels, confidence scores,
    inference time, and optionally a base64-encoded annotated image.
    """
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    try:
        image = bytes_to_cv2(content)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    h, w = image.shape[:2]
    detector = get_detector(model)
    detections, inference_ms = detector.detect(image, conf_threshold, iou_threshold)

    annotated_b64 = None
    if return_image:
        annotated = draw_detections(image, detections)
        annotated_b64 = image_to_b64(annotated)

    return DetectionResponse(
        detections=detections,
        num_detections=len(detections),
        inference_time_ms=inference_ms,
        model_name=model,
        image_width=w,
        image_height=h,
        annotated_image_b64=annotated_b64,
    )


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time frame-by-frame object detection.

    Protocol:
      Client → Server: JSON { "frame": "<base64 JPEG>", "conf": 0.35, "model": "nano" }
      Server → Client: JSON StreamFrame (detections + timing metadata)
    """
    await websocket.accept()
    logger.info("WebSocket client connected")

    frame_id = 0
    fps_samples = []
    last_ts = time.perf_counter()

    try:
        while True:
            data = await websocket.receive_json()
            b64_frame: Optional[str] = data.get("frame")
            conf: float = float(data.get("conf", 0.35))
            model_name: str = data.get("model", DEFAULT_MODEL)

            if not b64_frame:
                await websocket.send_json({"error": "Missing 'frame' field"})
                continue

            try:
                image = b64_to_image(b64_frame)
            except Exception as exc:
                await websocket.send_json({"error": f"Frame decode error: {exc}"})
                continue

            detector = get_detector(model_name)
            detections, inference_ms = detector.detect(image, conf)

            # FPS calculation (rolling window of 10 frames)
            now = time.perf_counter()
            fps_samples.append(now - last_ts)
            last_ts = now
            if len(fps_samples) > 10:
                fps_samples.pop(0)
            fps = round(1.0 / (sum(fps_samples) / len(fps_samples)), 1)

            frame = StreamFrame(
                frame_id=frame_id,
                detections=detections,
                num_detections=len(detections),
                fps=fps,
                inference_time_ms=inference_ms,
            )
            await websocket.send_text(frame.model_dump_json())
            frame_id += 1

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as exc:
        logger.exception(f"WebSocket error: {exc}")
        await websocket.close(code=1011)


# ─── Run directly ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
