/**
 * VisionAI Dashboard — app.js
 * Handles:
 *  - WebSocket real-time streaming from webcam
 *  - Image upload detection via REST API
 *  - Canvas bounding box rendering
 *  - Live metrics + Chart.js class frequency
 *  - Model info fetching
 */

// ─── Config ──────────────────────────────────────────────────────────────────
const API_BASE = "http://localhost:8000";
const WS_URL   = "ws://localhost:8000/ws/stream";

// ─── State ───────────────────────────────────────────────────────────────────
let webcamStream   = null;
let websocket      = null;
let frameId        = 0;
let isStreaming    = false;
let animFrameReq   = null;
let confThreshold  = 0.35;
let totalFrames    = 0;
let freqChart      = null;
let classFreqMap   = {};   // { className: count }

// ─── DOM refs ────────────────────────────────────────────────────────────────
const video        = document.getElementById("webcam-video");
const canvas       = document.getElementById("detection-canvas");
const ctx          = canvas.getContext("2d");
const placeholder  = document.getElementById("video-placeholder");
const fpsBadge     = document.getElementById("fps-badge");
const countBadge   = document.getElementById("detect-count-badge");
const detList      = document.getElementById("detection-list");
const mFps         = document.getElementById("metric-fps");
const mLatency     = document.getElementById("metric-latency");
const mObjects     = document.getElementById("metric-objects");
const mFrames      = document.getElementById("metric-frames");

// ─── Init ────────────────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  checkApiHealth();
  loadModelInfo();
  initFreqChart();
});

// ─── API health check ─────────────────────────────────────────────────────────
async function checkApiHealth() {
  const pill = document.getElementById("api-status");
  const text = document.getElementById("api-status-text");
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) });
    const data = await res.json();
    if (data.status === "ok") {
      pill.className = "status-pill connected";
      text.textContent = `Connected · ${data.device.toUpperCase()}`;
      showToast("Backend connected ✓", "success");
    } else {
      throw new Error("Backend returned non-ok status");
    }
  } catch {
    pill.className = "status-pill error";
    text.textContent = "Backend offline";
    showToast("Cannot reach backend at localhost:8000", "error");
  }
}

// ─── Model info ───────────────────────────────────────────────────────────────
async function loadModelInfo() {
  const model = document.getElementById("model-select").value;
  try {
    const res  = await fetch(`${API_BASE}/model/info?model=${model}`);
    const info = await res.json();
    renderModelInfo(info);
  } catch {
    document.getElementById("model-info-panel").innerHTML =
      `<div style="color:var(--text-muted);font-size:13px;">Could not load model info</div>`;
  }
}

function renderModelInfo(info) {
  document.getElementById("model-info-panel").innerHTML = `
    ${row("Model",   info.name)}
    ${row("Task",    info.task)}
    ${row("Classes", info.num_classes)}
    ${row("Device",  info.device.toUpperCase())}
    ${row("Input",   `${info.input_size}×${info.input_size}`)}
  `;
}

function row(label, value) {
  return `<div style="display:flex;justify-content:space-between;font-size:12px;">
    <span style="color:var(--text-muted)">${label}</span>
    <span style="color:var(--text-primary);font-family:'JetBrains Mono',monospace;font-weight:500">${value}</span>
  </div>`;
}

document.getElementById("model-select").addEventListener("change", () => {
  loadModelInfo();
  if (isStreaming) { stopWebcam(); startWebcam(); }
});

// ─── Tab switching ────────────────────────────────────────────────────────────
function switchTab(tab) {
  document.getElementById("tab-webcam").classList.toggle("active", tab === "webcam");
  document.getElementById("tab-upload").classList.toggle("active", tab === "upload");
  document.getElementById("tab-webcam-btn").classList.toggle("active", tab === "webcam");
  document.getElementById("tab-upload-btn").classList.toggle("active", tab === "upload");
  if (tab !== "webcam") stopWebcam();
}

// ─── Confidence slider ────────────────────────────────────────────────────────
function updateConf(val) {
  confThreshold = parseFloat(val);
  document.getElementById("conf-display").textContent = confThreshold.toFixed(2);
}

// ─── Webcam & WebSocket ───────────────────────────────────────────────────────
async function startWebcam() {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
  } catch (err) {
    showToast(`Camera error: ${err.message}`, "error");
    return;
  }

  video.srcObject = webcamStream;
  video.style.display = "block";
  placeholder.style.display = "none";
  fpsBadge.style.display = "block";
  countBadge.style.display = "block";
  document.getElementById("start-btn").style.display = "none";
  document.getElementById("stop-btn").style.display = "flex";

  await new Promise(resolve => video.onloadedmetadata = resolve);
  resizeCanvas();

  connectWebSocket();
  isStreaming = true;
  sendFrameLoop();
}

function stopWebcam() {
  isStreaming = false;
  cancelAnimationFrame(animFrameReq);

  if (websocket) { websocket.close(); websocket = null; }
  if (webcamStream) { webcamStream.getTracks().forEach(t => t.stop()); webcamStream = null; }

  video.style.display = "none";
  placeholder.style.display = "flex";
  fpsBadge.style.display = "none";
  countBadge.style.display = "none";
  document.getElementById("start-btn").style.display = "flex";
  document.getElementById("stop-btn").style.display = "none";
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Reset metrics
  mFps.textContent = "—";
  mLatency.textContent = "—";
  mObjects.textContent = "0";
}

function resizeCanvas() {
  canvas.width  = video.videoWidth  || video.clientWidth;
  canvas.height = video.videoHeight || video.clientHeight;
}

function connectWebSocket() {
  websocket = new WebSocket(WS_URL);
  websocket.onopen  = () => console.log("[WS] Connected");
  websocket.onclose = () => console.log("[WS] Disconnected");
  websocket.onerror = (e) => console.error("[WS] Error", e);
  websocket.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data);
      if (data.error) { console.warn("[WS]", data.error); return; }
      handleStreamFrame(data);
    } catch {}
  };
}

// Capture + send frames at ~15fps
let lastSent = 0;
const FRAME_INTERVAL = 66; // ms (~15fps)

function sendFrameLoop() {
  if (!isStreaming) return;

  animFrameReq = requestAnimationFrame((ts) => {
    if (ts - lastSent >= FRAME_INTERVAL && websocket?.readyState === WebSocket.OPEN) {
      lastSent = ts;
      const offscreen = document.createElement("canvas");
      offscreen.width  = video.videoWidth;
      offscreen.height = video.videoHeight;
      offscreen.getContext("2d").drawImage(video, 0, 0);
      const b64 = offscreen.toDataURL("image/jpeg", 0.7).split(",")[1];
      websocket.send(JSON.stringify({
        frame: b64,
        conf:  confThreshold,
        model: document.getElementById("model-select").value,
      }));
    }
    sendFrameLoop();
  });
}

// Handle incoming frame result
function handleStreamFrame(frame) {
  totalFrames++;
  mFps.textContent     = frame.fps.toFixed(1);
  mLatency.textContent = frame.inference_time_ms.toFixed(0);
  mObjects.textContent = frame.num_detections;
  mFrames.textContent  = totalFrames;
  fpsBadge.textContent = `${frame.fps.toFixed(1)} FPS`;
  countBadge.textContent = `${frame.num_detections} obj`;

  renderBBoxes(frame.detections);
  renderDetectionList(frame.detections);
  updateFreqChart(frame.detections);
}

// ─── Canvas bounding box renderer ─────────────────────────────────────────────
function renderBBoxes(detections) {
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const W = canvas.width;
  const H = canvas.height;

  for (const det of detections) {
    const { x1, y1, x2, y2 } = det.bbox;
    const px1 = x1 * W, py1 = y1 * H;
    const pw  = (x2 - x1) * W;
    const ph  = (y2 - y1) * H;
    const color = det.color;

    // Glow effect
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur  = 12;
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2.5;
    ctx.strokeRect(px1, py1, pw, ph);
    ctx.restore();

    // Label background pill
    const label    = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
    const fontSize = Math.max(11, Math.min(14, W / 90));
    ctx.font = `600 ${fontSize}px Inter, sans-serif`;
    const tw = ctx.measureText(label).width;
    const th = fontSize + 8;
    const lx = px1;
    const ly = py1 > th + 4 ? py1 - th - 2 : py1 + 2;

    ctx.fillStyle = color;
    roundRect(ctx, lx, ly, tw + 16, th, 5);

    // Label text — luminance-aware color
    const lum = luminance(color);
    ctx.fillStyle = lum > 0.4 ? "#000" : "#fff";
    ctx.fillText(label, lx + 8, ly + th - 5);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
  ctx.fill();
}

function luminance(hex) {
  const r = parseInt(hex.slice(1,3),16)/255;
  const g = parseInt(hex.slice(3,5),16)/255;
  const b = parseInt(hex.slice(5,7),16)/255;
  return 0.299*r + 0.587*g + 0.114*b;
}

// ─── Detection list sidebar ────────────────────────────────────────────────────
function renderDetectionList(detections) {
  if (!detections || detections.length === 0) {
    detList.innerHTML = `
      <div class="no-detections">
        <div class="nd-icon">🔍</div>
        <span>No objects detected</span>
      </div>`;
    return;
  }

  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  detList.innerHTML = sorted.map(det => `
    <div class="detection-item">
      <div class="det-color-dot" style="background:${det.color}"></div>
      <div class="det-content">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="det-class">${det.class_name}</span>
          <span class="det-conf">${(det.confidence*100).toFixed(1)}%</span>
        </div>
        <div class="det-conf-bar-bg">
          <div class="det-conf-bar" style="width:${(det.confidence*100).toFixed(1)}%"></div>
        </div>
      </div>
    </div>
  `).join("");
}

// ─── Class frequency chart ─────────────────────────────────────────────────────
function initFreqChart() {
  const chartCtx = document.getElementById("freq-chart").getContext("2d");
  freqChart = new Chart(chartCtx, {
    type: "bar",
    data: {
      labels: [],
      datasets: [{
        data: [],
        backgroundColor: [],
        borderWidth: 0,
        borderRadius: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { enabled: true } },
      scales: {
        x: {
          ticks: { color: "#55556a", font: { size: 10, family: "Inter" }, maxRotation: 30 },
          grid: { display: false },
        },
        y: {
          ticks: { color: "#55556a", font: { size: 10 }, stepSize: 1 },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
      },
    },
  });
}

function updateFreqChart(detections) {
  for (const det of detections) {
    classFreqMap[det.class_name] = (classFreqMap[det.class_name] || 0) + 1;
  }

  const sorted = Object.entries(classFreqMap)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8);

  freqChart.data.labels   = sorted.map(([k]) => k);
  freqChart.data.datasets[0].data  = sorted.map(([,v]) => v);
  freqChart.data.datasets[0].backgroundColor = sorted.map(() => "#00d4ff55");
  freqChart.update("none");
}

// ─── Image upload detection ────────────────────────────────────────────────────
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById("upload-zone").classList.add("drag-over");
}
function handleDragLeave(e) {
  document.getElementById("upload-zone").classList.remove("drag-over");
}
function handleDrop(e) {
  e.preventDefault();
  document.getElementById("upload-zone").classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) processUploadedFile(file);
}
function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) processUploadedFile(file);
}

async function processUploadedFile(file) {
  if (!file.type.startsWith("image/")) {
    showToast("Please upload a valid image file.", "error");
    return;
  }

  const loading = document.getElementById("upload-loading");
  loading.classList.add("visible");

  const formData = new FormData();
  formData.append("file", file);
  formData.append("conf_threshold", document.getElementById("upload-conf").value);
  formData.append("model", document.getElementById("model-select").value);
  formData.append("return_image", "true");

  try {
    const res = await fetch(`${API_BASE}/detect`, { method: "POST", body: formData });
    if (!res.ok) throw new Error(`Server error: ${res.status}`);
    const data = await res.json();

    // Show annotated result image
    const resultContainer = document.getElementById("result-container");
    const resultImage     = document.getElementById("result-image");
    resultImage.src = `data:image/png;base64,${data.annotated_image_b64}`;
    resultContainer.classList.add("visible");

    // Info chips
    document.getElementById("result-chips").innerHTML = `
      <span class="info-chip cyan">⚡ ${data.inference_time_ms.toFixed(1)}ms</span>
      <span class="info-chip purple">🎯 ${data.num_detections} objects</span>
      <span class="info-chip green">📐 ${data.image_width}×${data.image_height}</span>
    `;

    // Sidebar update
    renderDetectionList(data.detections);
    updateFreqChart(data.detections);
    mObjects.textContent = data.num_detections;
    mLatency.textContent = data.inference_time_ms.toFixed(0);

    document.getElementById("clear-btn").style.display = "flex";
    showToast(`${data.num_detections} objects detected in ${data.inference_time_ms.toFixed(1)}ms`, "success");

  } catch (err) {
    showToast(`Detection failed: ${err.message}`, "error");
    console.error(err);
  } finally {
    loading.classList.remove("visible");
  }
}

function clearResult() {
  document.getElementById("result-container").classList.remove("visible");
  document.getElementById("result-image").src = "";
  document.getElementById("clear-btn").style.display = "none";
  document.getElementById("file-input").value = "";
  renderDetectionList([]);
}

// ─── Toast notifications ───────────────────────────────────────────────────────
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(20px)";
    toast.style.transition = "all 0.3s ease";
    setTimeout(() => toast.remove(), 350);
  }, 3500);
}
