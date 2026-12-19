"""Unit tests for dataset conversion and the DeepPCB evaluation protocol."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from evaluate import iou, match, prf  # noqa: E402
from prepare_deeppcb import parse_annotation, to_yolo_line  # noqa: E402


def test_parse_annotation_commas_and_spaces(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("10,20,30,40,1\n50 60 70 80 6\nbad line\n1,2,3,4,9\n")
    assert parse_annotation(f) == [(10, 20, 30, 40, 0), (50, 60, 70, 80, 5)]


def test_parse_annotation_swapped_corners(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("30,40,10,20,2\n")
    assert parse_annotation(f) == [(10, 20, 30, 40, 1)]


def test_to_yolo_line_normalises_and_clips():
    assert to_yolo_line((0, 0, 640, 640, 3)) == "3 0.500000 0.500000 1.000000 1.000000"
    assert to_yolo_line((-10, 0, 64, 64, 0)) == "0 0.050000 0.050000 0.100000 0.100000"


def test_iou():
    a = np.array([0, 0, 10, 10.0])
    b = np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0], [20, 20, 30, 30.0]])
    np.testing.assert_allclose(iou(a, b), [1.0, 1 / 3, 0.0], atol=1e-6)


def test_match_counts_class_and_iou():
    gt = np.array([[0, 0, 10, 10.0], [20, 20, 30, 30.0]])
    gt_cls = np.array([0, 1])
    pred = np.array([[0, 0, 10, 10.0],   # correct
                     [20, 20, 30, 30.0],  # right place, wrong class
                     [0, 0, 10, 10.0]])   # duplicate of the first
    tp, fp, fn = match(pred, np.array([0, 2, 0]), np.array([0.9, 0.8, 0.7]), gt, gt_cls)
    assert tp.sum() == 1 and fp.sum() == 2 and fn.sum() == 1
    assert fn[1] == 1


def test_prf():
    p, r, f = prf(8, 2, 2)
    assert (p, r) == (0.8, 0.8) and abs(f - 0.8) < 1e-9
