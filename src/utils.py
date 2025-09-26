from collections import deque
import time
import cv2

class FPSMeter:
    def __init__(self, avg_over=30):
        self.avg_over = avg_over
        self.q = deque(maxlen=avg_over)
        self.last = None
        self.fps = 0.0

    def tick(self):
        now = time.time()
        if self.last is not None:
            self.q.append(now - self.last)
            if len(self.q) > 0:
                self.fps = len(self.q) / sum(self.q)
        self.last = now
        return self.fps

def draw_label(img, text, x, y):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x, y - h - 8), (x + w + 10, y), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

class ScoreSmoother:
    def __init__(self, window=12):
        from collections import deque
        self.window = window
        self.buf = deque(maxlen=window)

    def update(self, score: float) -> float:
        self.buf.append(score)
        return sum(self.buf)/len(self.buf)

    def ready(self, min_frames: int) -> bool:
        return len(self.buf) >= min_frames
