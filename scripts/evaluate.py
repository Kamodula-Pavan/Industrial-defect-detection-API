"""Evaluate a trained model on the held-out DeepPCB test set (500 images).

Reports two things:
  1. COCO-style mAP@0.5 and mAP@0.5:0.95 (Ultralytics validator), per class.
  2. The DeepPCB benchmark protocol: a detection is correct if it has the same
     class as a ground-truth box and IoU > 0.33; precision, recall and F-score
     are computed at a fixed confidence threshold, as they would be in deployment.

Also measures single-image CPU latency. Writes results/metrics.json.

Usage:
    python scripts/evaluate.py --data data/deeppcb_yolo/deeppcb.yaml \
        --weights models/deeppcb_yolo11n.pt --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between one box a (4,) and many boxes b (N, 4), xyxy."""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def load_gt(label_file: Path, size: int = 640) -> tuple[np.ndarray, np.ndarray]:
    rows = [list(map(float, l.split())) for l in label_file.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    a = np.array(rows)
    c, cx, cy, w, h = a.T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * size
    return boxes, c.astype(int)


def match(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, thr=0.33):
    """Greedy matching by confidence. Returns per-class TP, FP, FN counts."""
    tp = np.zeros(6, int); fp = np.zeros(6, int); fn = np.zeros(6, int)
    used = np.zeros(len(gt_boxes), bool)
    for i in np.argsort(-pred_conf):
        c = pred_cls[i]
        cand = np.where((gt_cls == c) & ~used)[0]
        if len(cand):
            ious = iou(pred_boxes[i], gt_boxes[cand])
            j = int(np.argmax(ious))
            if ious[j] > thr:
                used[cand[j]] = True
                tp[c] += 1
                continue
        fp[c] += 1
    for c in gt_cls[~used]:
        fn[c] += 1
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/deeppcb_yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.40, help="chosen on val by tune_threshold.py")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default="results/metrics.json")
    args = ap.parse_args()

    model = YOLO(args.weights)

    # 1) COCO-style mAP on the test split
    v = model.val(data=args.data, split=args.split, imgsz=640, batch=16, device=args.device,
                  plots=True, project="runs/eval", name=args.split, exist_ok=True, verbose=False)
    per_class_map50 = {CLASS_NAMES[i]: round(float(v.box.ap50[k]), 4)
                       for k, i in enumerate(v.box.ap_class_index)}

    # 2) DeepPCB protocol (IoU > 0.33) at a fixed threshold + latency
    root = Path(args.data).parent
    imgs = sorted((root / "images" / args.split).glob("*.jpg"))
    TP = np.zeros(6, int); FP = np.zeros(6, int); FN = np.zeros(6, int)
    latencies = []
    for k, p in enumerate(imgs):
        im = cv2.imread(str(p))
        t0 = time.perf_counter()
        r = model.predict(im, conf=args.conf, iou=0.5, imgsz=640, device=args.device,
                          verbose=False)[0]
        if k >= 5:  # skip warm-up
            latencies.append((time.perf_counter() - t0) * 1000)
        gb, gc = load_gt(root / "labels" / args.split / f"{p.stem}.txt")
        tp, fp, fn = match(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                           r.boxes.conf.cpu().numpy(), gb, gc)
        TP += tp; FP += fp; FN += fn

    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        p, rc, f = prf(TP[c], FP[c], FN[c])
        per_class[name] = {"precision": round(p, 4), "recall": round(rc, 4), "f1": round(f, 4),
                           "mAP50": per_class_map50.get(name)}
    P, R, F = prf(TP.sum(), FP.sum(), FN.sum())

    metrics = {
        "weights": Path(args.weights).name,
        "split": args.split,
        "images": len(imgs),
        "boxes": int(TP.sum() + FN.sum()),
        "mAP50": round(float(v.box.map50), 4),
        "mAP50_95": round(float(v.box.map), 4),
        "deeppcb_protocol": {"iou_threshold": 0.33, "conf_threshold": args.conf,
                             "precision": round(P, 4), "recall": round(R, 4),
                             "f_score": round(F, 4)},
        "per_class": per_class,
        "latency_ms": {"median": round(statistics.median(latencies), 1),
                       "p95": round(float(np.percentile(latencies, 95)), 1),
                       "hardware": f"{platform.processor() or platform.machine()} CPU, "
                                   "2 cores, batch 1, 640x640, end-to-end predict()"},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
