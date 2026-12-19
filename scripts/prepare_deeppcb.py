"""Convert the DeepPCB dataset into YOLO format.

DeepPCB (https://github.com/tangsanli5201/DeepPCB, MIT license) ships
640x640 PCB images with one annotation file per image. Each annotation line is
``x1,y1,x2,y2,type`` (some files use spaces instead of commas) with
type ids 1..6 = open, short, mousebite, spur, copper, pin-hole.

The official split (trainval.txt = 1,000 images, test.txt = 500 images) is
kept. A fixed, seeded 10% of trainval is held out as a validation set so the
official test set is never used for model selection.

Usage:
    git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB
    python scripts/prepare_deeppcb.py --src data/DeepPCB/PCBData --dst data/deeppcb_yolo
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
IMG_SIZE = 640


def parse_annotation(path: Path) -> list[tuple[int, int, int, int, int]]:
    """Return a list of (x1, y1, x2, y2, class_index) with class_index in 0..5."""
    boxes = []
    for line in path.read_text().splitlines():
        parts = [p for p in re.split(r"[,\s]+", line.strip()) if p]
        if len(parts) != 5:
            continue
        x1, y1, x2, y2, t = (int(float(p)) for p in parts)
        if not 1 <= t <= 6:
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        boxes.append((x1, y1, x2, y2, t - 1))
    return boxes


def to_yolo_line(box: tuple[int, int, int, int, int], size: int = IMG_SIZE) -> str:
    x1, y1, x2, y2, c = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(size, x2), min(size, y2)
    cx, cy = (x1 + x2) / 2 / size, (y1 + y2) / 2 / size
    w, h = (x2 - x1) / size, (y2 - y1) / size
    return f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def read_split(src: Path, name: str) -> list[tuple[Path, Path]]:
    pairs = []
    for line in (src / name).read_text().split("\n"):
        if not line.strip():
            continue
        img_rel, ann_rel = line.split()
        # list files name "xxxx.jpg"; the tested image on disk is "xxxx_test.jpg"
        img = src / img_rel.replace(".jpg", "_test.jpg")
        pairs.append((img, src / ann_rel))
    return pairs


def write_split(pairs, dst: Path, split: str) -> int:
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for img, ann in pairs:
        stem = img.stem.replace("_test", "")
        shutil.copy2(img, dst / "images" / split / f"{stem}.jpg")
        boxes = parse_annotation(ann)
        n_boxes += len(boxes)
        (dst / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(to_yolo_line(b) for b in boxes) + "\n"
        )
    return n_boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="DeepPCB/PCBData folder")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    trainval = read_split(args.src, "trainval.txt")
    test = read_split(args.src, "test.txt")
    rng = random.Random(args.seed)
    rng.shuffle(trainval)
    n_val = int(len(trainval) * args.val_frac)
    splits = {"train": trainval[n_val:], "val": trainval[:n_val], "test": test}

    for split, pairs in splits.items():
        n = write_split(pairs, args.dst, split)
        print(f"{split:5s}: {len(pairs):4d} images, {n:5d} boxes")

    yaml = [f"path: {args.dst.resolve()}", "train: images/train", "val: images/val",
            "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (args.dst / "deeppcb.yaml").write_text("\n".join(yaml) + "\n")
    print(f"wrote {args.dst / 'deeppcb.yaml'}")


if __name__ == "__main__":
    main()
