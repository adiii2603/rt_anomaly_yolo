import argparse
import time
import yaml
import cv2
from pathlib import Path
from ultralytics import YOLO
from alerting import AlertManager
from utils import FPSMeter, ScoreSmoother, draw_label
import torch

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="Path to trained weights or YOLO model name")
    ap.add_argument("--source", default=None, help="0 (webcam) or RTSP/HTTP video URL or path to file")
    ap.add_argument("--config", default="configs/app.yaml", help="App config path")
    ap.add_argument("--show", action="store_true", help="Show annotated frames")
    ap.add_argument("--save", action="store_true", help="Save annotated video to runs/")
    return ap.parse_args()

def load_cfg(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    model_name = args.weights or cfg.get("model", "yolov8n.pt")
    source = args.source if args.source is not None else cfg.get("source", 0)
    device_cfg = cfg.get("device", 0)
    device = "cuda:0" if torch.cuda.is_available() and device_cfg not in ("cpu", -1) else "cpu"

    imgsz = cfg.get("imgsz", 640)
    conf = cfg.get("conf", 0.25)
    iou = cfg.get("iou", 0.45)
    max_det = cfg.get("max_det", 300)

    anomaly_class_ids = set(cfg.get("anomaly_class_ids", [0]))
    smooth_win = cfg.get("smoothing", {}).get("window", 12)
    min_frames = cfg.get("smoothing", {}).get("min_frames", 6)

    alert_cfg = cfg.get("alerting", {})
    score_th = alert_cfg.get("score_threshold", 0.5)
    cooldown_sec = alert_cfg.get("cooldown_sec", 20)
    do_snapshot = alert_cfg.get("snapshot", True)

    model = YOLO(model_name)
    cap = cv2.VideoCapture(0 if str(source) == "0" else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    # Output writer
    writer = None
    out_dir = Path("runs")
    out_dir.mkdir(exist_ok=True, parents=True)
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        ts = int(time.time())
        writer = cv2.VideoWriter(str(out_dir / f"out_{ts}.mp4"), fourcc, 25.0,
                                 (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

    fpsm = FPSMeter()
    smoother = ScoreSmoother(window=smooth_win)
    alerter = AlertManager(out_dir=str(out_dir / "logs"), email_cfg=alert_cfg.get("email", {}))
    alerter.set_cooldown(cooldown_sec)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Inference
        results = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False)
        pred = results[0]

        anomaly_score = 0.0
        if pred.boxes is not None and len(pred.boxes) > 0:
            for b in pred.boxes:
                cls_id = int(b.cls.item())
                conf_i = float(b.conf.item())
                if cls_id in anomaly_class_ids:
                    anomaly_score = max(anomaly_score, conf_i)
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    draw_label(frame, f"anomaly {conf_i:.2f}", x1, y1)

        smoothed = smoother.update(anomaly_score)
        fps = fpsm.tick()

        draw_label(frame, f"score={smoothed:.2f} fps={fps:.1f}", 10, 30)

        if smoother.ready(min_frames) and smoothed >= score_th:
            triggered, snap = alerter.maybe_alert(label="anomaly", score=smoothed, frame=frame, do_snapshot=do_snapshot)
            if triggered:
                draw_label(frame, "ALERT TRIGGERED", 10, 60)

        if args.show:
            cv2.imshow("Anomaly Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        if writer is not None:
            writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
