# VisionAI — Real-Time Object Detection System 🎯

A production-grade, full-stack real-time object detection system powered by **YOLOv8**, **FastAPI**, and a stunning dark-mode web dashboard.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Real-Time Webcam Detection** | WebSocket streaming at ~15 FPS with Canvas overlay |
| **Image Upload Detection** | Drag & drop with instant annotated result |
| **REST API** | `/detect`, `/model/info`, `/health` endpoints |
| **WebSocket Stream** | `/ws/stream` for live frame-by-frame inference |
| **Model Selection** | YOLOv8 Nano / Small / Medium / Large |
| **Confidence Slider** | Live threshold adjustment |
| **Class Frequency Chart** | Chart.js live bar chart |
| **Training Pipeline** | Fine-tune YOLOv8 on custom datasets |
| **Evaluation** | mAP@50, mAP@50:95, per-class AP |

---

## 📁 Project Structure

```
vision-project/
├── backend/
│   ├── main.py           ← FastAPI app (REST + WebSocket)
│   ├── detector.py       ← YOLOv8 detection engine
│   ├── models.py         ← Pydantic data models
│   ├── utils.py          ← Image processing utils
│   └── requirements.txt
├── frontend/
│   ├── index.html        ← Dashboard UI
│   ├── style.css         ← Premium dark theme
│   └── app.js            ← WebSocket + Canvas logic
├── training/
│   ├── train.py          ← Fine-tuning script
│   ├── evaluate.py       ← Evaluation script
│   └── dataset_prep.py  ← COCO → YOLO converter
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Python dependencies

```bash
cd vision-project/backend
pip install -r requirements.txt
```

> **Requires**: Python 3.10+. YOLOv8 model weights (~6MB) auto-download on first run.

### 2. Start the backend

```bash
# From the backend/ directory
python main.py

# Or with uvicorn directly
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Backend runs at: `http://localhost:8000`  
API docs at: `http://localhost:8000/docs`

### 3. Open the dashboard

Open `frontend/index.html` directly in your browser, or serve it:

```bash
cd vision-project/frontend
python -m http.server 3000
# Open http://localhost:3000
```

### 4. Use it!

- Click **▶ Start Camera** on the Webcam tab to begin real-time detection
- Switch to **Image Upload** and drag & drop any image

---

## 📡 API Reference

### `GET /health`
```json
{ "status": "ok", "model_loaded": true, "device": "cpu", "version": "1.0.0" }
```

### `GET /model/info?model=nano`
```json
{ "name": "nano", "task": "object_detection", "num_classes": 80, "input_size": 640, "device": "cpu" }
```

### `POST /detect`
```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg" \
  -F "conf_threshold=0.4" \
  -F "model=nano"
```

**Response:**
```json
{
  "num_detections": 3,
  "inference_time_ms": 42.1,
  "detections": [
    { "class_name": "person", "confidence": 0.92, "bbox": {...}, "color": "#00d4ff" }
  ],
  "annotated_image_b64": "iVBORw0KGgo..."
}
```

### `WebSocket /ws/stream`
```js
// Client sends:
{ "frame": "<base64 JPEG>", "conf": 0.35, "model": "nano" }

// Server responds:
{ "frame_id": 42, "detections": [...], "fps": 14.2, "inference_time_ms": 38.5 }
```

---

## 🏋️ Training on Custom Data

### 1. Prepare your dataset

```bash
# Convert COCO annotations to YOLO format
python training/dataset_prep.py \
  --format coco \
  --ann /path/to/annotations.json \
  --images /path/to/images/ \
  --out ./my_dataset \
  --val-split 0.1
```

### 2. Fine-tune

```bash
python training/train.py \
  --data ./my_dataset/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --batch 16 \
  --imgsz 640
```

### 3. Evaluate

```bash
python training/evaluate.py \
  --model runs/train/exp/weights/best.pt \
  --data ./my_dataset/data.yaml
```

### 4. Use your fine-tuned model

Point the backend to your weights:
```python
# In detector.py → SUPPORTED_MODELS
"custom": "runs/train/exp/weights/best.pt"
```

---

## 🖥️ System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11+ |
| RAM | 4 GB | 8 GB |
| GPU | None (CPU mode) | NVIDIA CUDA GPU |
| Browser | Chrome / Firefox | Chrome (for WebRTC) |

---

## 📄 License

MIT — free to use, modify, and distribute.
