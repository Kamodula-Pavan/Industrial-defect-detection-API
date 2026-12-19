"""Fine-tune a YOLO11 detector on DeepPCB.

Starts from COCO-pretrained ``yolo11n.pt`` (downloaded automatically by
Ultralytics). Augmentations that would break PCB geometry semantics (HSV
colour shifts on binarised images) are turned off; flips are kept because
defect types are orientation-invariant.

Usage:
    python scripts/train.py --data data/deeppcb_yolo/deeppcb.yaml --epochs 60
    python scripts/train.py --data ... --hours 1.5     # train for a fixed time budget (CPU)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hours", type=float, default=None, help="time budget; overrides --epochs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="deeppcb_yolo11n")
    args = ap.parse_args()

    model = YOLO(args.model)
    kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=0,
        deterministic=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,  # images are binarised grayscale
        fliplr=0.5, flipud=0.5,
        mosaic=1.0, close_mosaic=5,
        patience=0,
        plots=True,
    )
    if args.hours:
        kwargs["time"] = args.hours
    if args.device is not None:
        kwargs["device"] = args.device
    model.train(**kwargs)

    best = Path(args.project) / args.name / "weights" / "best.pt"
    out = Path("models") / "deeppcb_yolo11n.pt"
    out.parent.mkdir(exist_ok=True)
    shutil.copy2(best, out)
    print(f"copied {best} -> {out}")


if __name__ == "__main__":
    main()
