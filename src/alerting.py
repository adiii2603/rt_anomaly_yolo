import os
import time
import csv
from pathlib import Path
from typing import Optional
import cv2

try:
    import yagmail
except Exception:
    yagmail = None

class AlertManager:
    def __init__(self, out_dir: str, email_cfg: dict):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.events_csv = self.out_dir / "events.csv"
        self._ensure_csv()
        self.email_cfg = email_cfg or {}
        self.last_alert_ts = 0.0
        self.cooldown_sec = 20

    def set_cooldown(self, seconds: int):
        self.cooldown_sec = seconds

    def _ensure_csv(self):
        if not self.events_csv.exists():
            with open(self.events_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timestamp", "label", "score", "snapshot_path"])

    def _log(self, label: str, score: float, snapshot_path: Optional[str]):
        with open(self.events_csv, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), label, f"{score:.3f}", snapshot_path or ""])

    def _send_email(self, subject: str, body: str, attachment: Optional[str] = None):
        cfg = self.email_cfg
        if not cfg.get("enabled"):
            return
        if yagmail is None:
            print("[Alert] yagmail not installed; skipping email.")
            return
        to = cfg.get("to")
        sender = cfg.get("from")
        if not (to and sender):
            print("[Alert] email 'to'/'from' not configured; skipping.")
            return
        yag = yagmail.SMTP(sender)  # uses stored OAuth/app password
        yag.send(to=to, subject=subject, contents=[body, attachment] if attachment else [body])

    def maybe_alert(self, label: str, score: float, frame, do_snapshot=True):
        now = time.time()
        if (now - self.last_alert_ts) < self.cooldown_sec:
            return False, None
        snapshot_path = None
        if do_snapshot:
            snap_dir = self.out_dir / "events"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snapshot_path = snap_dir / f"event_{int(now)}.jpg"
            cv2.imwrite(str(snapshot_path), frame)
        self._log(label, score, str(snapshot_path) if snapshot_path else None)
        self._send_email(subject=f"[ALERT] {label} score={score:.2f}",
                         body="An anomaly event was detected.",
                         attachment=str(snapshot_path) if snapshot_path else None)
        self.last_alert_ts = now
        return True, str(snapshot_path) if snapshot_path else None
