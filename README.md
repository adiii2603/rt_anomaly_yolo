# Real-Time Operational Anomaly Detection (YOLO + OpenCV)

This project provides a **real-time video analytics pipeline** to detect operational anomalies from live streams (webcam/RTSP),
raise alerts, and log events. It uses **Ultralytics YOLO** for detection and **OpenCV** for streaming & rendering.

## Quickstart

1) Create a fresh Python 3.10+ environment and install deps:
```bash
pip install -r requirements.txt
# (Install torch/torchvision matching your CUDA separately if needed)
```

2) (Optional) Fine‑tune YOLO on your data:
- Prepare a dataset in YOLO format (images + labels) and a `configs/dataset.yaml` like:
```yaml
path: data
train: images/train
val: images/val
names:
  0: anomaly
  1: no_hardhat
  2: unsafe_posture
```
- Start training:
```bash
python src/train.py --data configs/dataset.yaml --model yolov8n.pt --epochs 50
```
The best weights will be saved in `runs/train/.../weights/best.pt`.

3) Run real-time inference on webcam (0) or RTSP:
```bash
python src/stream_infer.py --weights weights/best.pt --source 0
# or
python src/stream_infer.py --weights weights/best.pt --source rtsp://user:pass@host:554/stream
```

4) Alerts & Logs
- Alerts are triggered when a **smoothed anomaly score** exceeds a configurable threshold.
- Events are logged to `runs/logs/events.csv` and snapshots to `runs/events/`.
- Optional email alerts via SMTP can be enabled in `configs/app.yaml`.

## Accuracy Notes (~90% target)
- Curate representative anomaly clips; balance normal vs anomaly.
- Use augmentations (lighting, blur, occlusion) + robust validation split.
- Tune `conf/iou`, class filtering, and the **temporal smoothing** window in `app.yaml`.
- Calibrate thresholds using your validation videos (maximize F1).

## Repo Layout
```
rt_anomaly_yolo/
├─ configs/
│  ├─ app.yaml          # App/runtime config (thresholds, classes, cooldown, etc.)
│  └─ dataset.yaml      # (example) YOLO dataset config you will customize
├─ data/                # Put your dataset here (images/, labels/)
├─ runs/                # Logs, events, outputs
├─ src/
│  ├─ stream_infer.py   # Real-time inference from webcam/RTSP
│  ├─ train.py          # Fine-tune YOLO
│  ├─ alerting.py       # Alerts (log/email/snapshot) with cooldowns
│  └─ utils.py          # Helpers (smoothing, drawing, FPS)
├─ weights/             # Place your trained/best.pt here
├─ requirements.txt
└─ README.md
```

---

**Tip:** Start with `yolov8n.pt` for speed; move to `yolov8s/m` for higher accuracy after profiling.
