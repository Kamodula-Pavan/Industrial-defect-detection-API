"""End-to-end tests of the HTTP API using the trained model in models/."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

ASSETS = Path(__file__).parent / "assets"
DEFECT_IMG = ASSETS / "pcb_defective.jpg"
CLEAN_IMG = ASSETS / "pcb_template.jpg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan -> loads the model once
        yield c


def _upload(path: Path, field: str = "file"):
    return {field: (path.name, path.read_bytes(), "image/jpeg")}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model").json()
    assert set(info["classes"].values()) == {"open", "short", "mousebite", "spur",
                                             "copper", "pin-hole"}
    assert info["imgsz"] == 640


def test_predict_finds_defects(client):
    r = client.post("/predict", files=_upload(DEFECT_IMG))
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "FAIL"
    assert body["num_defects"] >= 1
    assert body["num_defects"] == len(body["detections"]) == sum(body["defect_counts"].values())
    for d in body["detections"]:
        b = d["box"]
        assert 0 <= b["x1"] < b["x2"] <= body["width"]
        assert 0 <= b["y1"] < b["y2"] <= body["height"]
        assert 0 <= d["confidence"] <= 1


def test_defect_free_template_passes(client):
    body = client.post("/predict", files=_upload(CLEAN_IMG), params={"conf": 0.5}).json()
    assert body["verdict"] == "PASS"
    assert body["num_defects"] == 0


def test_conf_threshold_is_monotonic(client):
    lo = client.post("/predict", files=_upload(DEFECT_IMG), params={"conf": 0.1}).json()
    hi = client.post("/predict", files=_upload(DEFECT_IMG), params={"conf": 0.9}).json()
    assert lo["num_defects"] >= hi["num_defects"]


def test_batch(client):
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in (DEFECT_IMG, CLEAN_IMG)]
    body = client.post("/predict/batch", files=files, params={"conf": 0.5}).json()
    assert len(body["results"]) == 2
    assert body["failed_images"] == 1
    assert body["total_defects"] == sum(r["num_defects"] for r in body["results"])


def test_annotated_image(client):
    r = client.post("/predict/image", files=_upload(DEFECT_IMG))
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-verdict"] == "FAIL"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (640, 640, 3)


def test_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_rejects_wrong_content_type(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_empty(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"", "image/jpeg")})
    assert r.status_code == 400
