"""Thin wrapper around an Ultralytics YOLO model for PCB defect detection."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# BGR colours, one per class, for annotated output images
PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
           (49, 210, 207), (10, 249, 72)]


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class DefectDetector:
    def __init__(self, weights: str | Path, conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 640, device: str = "cpu") -> None:
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"model weights not found: {self.weights}")
        self.model = YOLO(str(self.weights))
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.names: dict[int, str] = dict(self.model.names)
        self._lock = threading.Lock()  # YOLO predictor is not thread-safe
        self.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8))  # warm-up

    def predict(self, image_bgr: np.ndarray, conf: float | None = None
                ) -> tuple[list[Detection], float]:
        """Run detection. Returns detections and inference time in ms."""
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        with self._lock:
            result = self.model.predict(
                image_bgr, conf=self.conf if conf is None else conf, iou=self.iou,
                imgsz=self.imgsz, device=self.device, verbose=False,
            )[0]
        ms = (time.perf_counter() - t0) * 1000
        dets = []
        for xyxy, c, s in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                              result.boxes.conf.tolist(), strict=True):
            cid = int(c)
            dets.append(Detection(self.names[cid], cid, round(float(s), 4),
                                  tuple(round(v, 1) for v in xyxy)))
        return dets, ms

    @staticmethod
    def draw(image_bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        out = image_bgr.copy()
        for d in dets:
            x1, y1, x2, y2 = map(int, d.box)
            col = PALETTE[d.class_id % len(PALETTE)]
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            txt = f"{d.label} {d.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), col, -1)
            cv2.putText(out, txt, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 1, cv2.LINE_AA)
        return out
