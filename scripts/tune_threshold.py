"""Pick the deployment confidence threshold on the validation split.

Sweeps thresholds, scores each with the DeepPCB protocol (IoU > 0.33) on the
100 held-out validation images, and prints the F-score-maximising value.
The test split is never touched here.

Usage:
    python scripts/tune_threshold.py --data data/deeppcb_yolo/deeppcb.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from evaluate import load_gt, match, prf
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/deeppcb_yolo11n.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = YOLO(args.weights)
    root = Path(args.data).parent
    cache = []
    for p in sorted((root / "images" / "val").glob("*.jpg")):
        r = model.predict(cv2.imread(str(p)), conf=0.05, iou=0.5, imgsz=640,
                          device=args.device, verbose=False)[0]
        cache.append((r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                      r.boxes.conf.cpu().numpy(),
                      *load_gt(root / "labels" / "val" / f"{p.stem}.txt")))

    best = (0.0, 0.0)
    print("conf  precision  recall  f_score")
    for thr in np.arange(0.10, 0.80, 0.05):
        TP = FP = FN = 0
        for boxes, cls, conf, gb, gc in cache:
            keep = conf >= thr
            tp, fp, fn = match(boxes[keep], cls[keep], conf[keep], gb, gc)
            TP += tp.sum(); FP += fp.sum(); FN += fn.sum()
        p, r, f = prf(TP, FP, FN)
        print(f"{thr:.2f}  {p:9.4f}  {r:6.4f}  {f:7.4f}")
        best = max(best, (f, round(float(thr), 2)))
    print(f"best threshold on validation: {best[1]} (F-score {best[0]:.4f})")


if __name__ == "__main__":
    main()
