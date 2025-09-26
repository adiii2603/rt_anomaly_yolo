
import time
from pathlib import Path
import tempfile
import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

# ---------- Sidebar: Controls ----------
st.set_page_config(page_title="Real-Time Anomaly Detection (YOLO + OpenCV)", layout="wide")
st.title("🔴 Real-Time Operational Anomaly Detection")
st.caption("YOLO + OpenCV • Streamlit UI")

with st.sidebar:
    st.header("Settings")
    weights_path = st.text_input("Weights (.pt) or model name", "yolov8n.pt",
                                 help="e.g., yolov8n.pt or runs/detect/train/weights/best.pt")
    imgsz = st.slider("Image size", 320, 1280, 640, 32)
    conf_th = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.01)
    iou_th = st.slider("IoU threshold", 0.1, 0.9, 0.45, 0.01)
    max_det = st.number_input("Max detections", 1, 300, 100, 1)
    anomaly_cls_text = st.text_input("Anomaly class IDs (comma-separated)", "0",
                                     help="Indices from your dataset.yaml (e.g., 0,2)")
    smoothing_win = st.slider("Smoothing window (frames)", 1, 60, 12, 1)
    score_threshold = st.slider("Alert score threshold", 0.1, 1.0, 0.5, 0.05)
    min_frames = st.slider("Min frames before alerting", 1, 60, 6, 1)

    run_mode = st.radio("Run mode", ["Upload video", "RTSP/HTTP URL"], index=0)
    rtsp_url = st.text_input("RTSP/HTTP URL", "rtsp://user:pass@host:554/stream")
    run_button = st.button("▶ Run")

# ---------- Helpers ----------
@st.cache_resource(show_spinner=True)
def load_model(weights: str):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(weights)
    # set model to eval; device is handled by predict() argument later
    return model, device

class ScoreSmoother:
    def __init__(self, window=12):
        from collections import deque
        self.buf = deque(maxlen=window)
    def update(self, v: float) -> float:
        self.buf.append(v)
        return sum(self.buf)/len(self.buf)
    def ready(self, n: int) -> bool:
        return len(self.buf) >= n

def draw_label(img, text, x, y):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x, y - h - 8), (x + w + 10, y), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def yolo_infer_stream(cap, model, device, params, placeholder, progress=None, record=False):
    # Optional video writer
    writer = None
    out_path = None
    if record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        out_path = Path(tempfile.gettempdir()) / f"annotated_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    smoother = ScoreSmoother(window=params['smoothing_win'])
    anomaly_set = set(params['anomaly_ids'])
    frames = 0
    alerts = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        results = model.predict(
            source=frame,
            imgsz=params['imgsz'],
            conf=params['conf'],
            iou=params['iou'],
            max_det=params['max_det'],
            device=device,
            verbose=False
        )
        pred = results[0]
        anomaly_score = 0.0

        if pred.boxes is not None and len(pred.boxes) > 0:
            for b in pred.boxes:
                cls_id = int(b.cls.item())
                conf_i = float(b.conf.item())
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                color = (0, 255, 0)
                if cls_id in anomaly_set:
                    color = (0, 0, 255)
                    anomaly_score = max(anomaly_score, conf_i)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                draw_label(frame, f"{cls_id}:{conf_i:.2f}", x1, max(30, y1))

        smoothed = smoother.update(anomaly_score)
        draw_label(frame, f"score={smoothed:.2f}", 10, 30)

        if smoother.ready(params['min_frames']) and smoothed >= params['score_threshold']:
            alerts += 1
            draw_label(frame, "ALERT", 10, 60)

        # BGR->RGB for Streamlit
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        placeholder.image(rgb, channels="RGB", use_container_width=True)

        if writer is not None:
            writer.write(frame)

        if progress is not None and params.get('total_frames'):
            progress.progress(min(frames / params['total_frames'], 1.0))

    if writer is not None:
        writer.release()
    return alerts, out_path

# ---------- Main UI ----------
uploaded = None
if run_mode == "Upload video":
    uploaded = st.file_uploader("Upload a video file (mp4, avi, mov)", type=["mp4", "avi", "mov"])

model, device = load_model(weights_path)

if run_button:
    # Parse anomaly class IDs
    try:
        anomaly_ids = [int(x.strip()) for x in anomaly_cls_text.split(",") if x.strip() != ""]
    except ValueError:
        st.error("Invalid anomaly class IDs. Please enter integers separated by commas.")
        st.stop()

    params = dict(
        imgsz=imgsz,
        conf=conf_th,
        iou=iou_th,
        max_det=int(max_det),
        anomaly_ids=anomaly_ids,
        smoothing_win=int(smoothing_win),
        score_threshold=float(score_threshold),
        min_frames=int(min_frames)
    )

    placeholder = st.empty()
    progress = st.progress(0.0)

    if run_mode == "Upload video":
        if uploaded is None:
            st.warning("Please upload a video.")
            st.stop()
        # Save to temp file
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            st.error("Could not open the uploaded video.")
            st.stop()

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else None
        params['total_frames'] = total

        alerts, out_path = yolo_infer_stream(cap, model, device, params, placeholder, progress, record=True)
        cap.release()

        st.success(f"Done! Alerts triggered: {alerts}")
        if out_path and Path(out_path).exists():
            with open(out_path, "rb") as f:
                st.download_button(
                    "Download annotated video",
                    data=f,
                    file_name=Path(out_path).name,
                    mime="video/mp4"
                )

    else:  # RTSP/HTTP URL
        url = rtsp_url.strip()
        if not url:
            st.warning("Please enter a valid RTSP/HTTP URL.")
            st.stop()

        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            st.error("Could not open the stream. Check the URL/credentials/firewall.")
            st.stop()

        params['total_frames'] = None
        alerts, out_path = yolo_infer_stream(cap, model, device, params, placeholder, progress=None, record=False)
        cap.release()
        st.info(f"Stream ended. Alerts triggered: {alerts}")
