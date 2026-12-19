"""FastAPI service for PCB surface-defect detection.

Endpoints
---------
GET  /health          liveness + model status
GET  /model           model metadata (classes, thresholds)
POST /predict         one image  -> JSON detections + PASS/FAIL verdict
POST /predict/batch   many images -> JSON per image + summary
POST /predict/image   one image  -> annotated JPEG
"""

from __future__ import annotations

import logging
from collections import Counter
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from app import __version__
from app.config import settings
from app.detector import DefectDetector
from app.schemas import BatchOut, Box, DetectionOut, HealthOut, ModelInfoOut, PredictionOut

log = logging.getLogger("defect-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "application/octet-stream"}
state: dict[str, DefectDetector | None] = {"detector": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("loading model from %s", settings.model_path)
    state["detector"] = DefectDetector(
        settings.model_path, conf=settings.conf_threshold, iou=settings.iou_threshold,
        imgsz=settings.imgsz, device=settings.device)
    log.info("model ready: %s", state["detector"].names)
    yield
    state["detector"] = None


app = FastAPI(
    title="Industrial Defect Detection API",
    description="Detects six types of PCB surface defects (open, short, mousebite, "
                "spur, spurious copper, pin-hole) with a YOLO11 model trained on DeepPCB.",
    version=__version__,
    lifespan=lifespan,
)


def _detector() -> DefectDetector:
    det = state["detector"]
    if det is None:
        raise HTTPException(503, "model not loaded")
    return det


async def _read_image(file: UploadFile) -> np.ndarray:
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported content type: {file.content_type}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    return img


async def _run(file: UploadFile, conf: float | None) -> tuple[PredictionOut, np.ndarray, list]:
    img = await _read_image(file)
    dets, ms = await run_in_threadpool(_detector().predict, img, conf)
    counts = Counter(d.label for d in dets)
    out = PredictionOut(
        filename=file.filename, width=img.shape[1], height=img.shape[0],
        num_defects=len(dets), verdict="FAIL" if dets else "PASS",
        defect_counts=dict(counts), inference_ms=round(ms, 1),
        detections=[DetectionOut(label=d.label, class_id=d.class_id, confidence=d.confidence,
                                 box=Box(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3]))
                    for d in dets],
    )
    return out, img, dets


ConfQuery = Query(None, ge=0.01, le=0.99, description="override the confidence threshold")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(status="ok", model_loaded=state["detector"] is not None)


@app.get("/model", response_model=ModelInfoOut)
def model_info() -> ModelInfoOut:
    d = _detector()
    return ModelInfoOut(weights=d.weights.name, classes=d.names, imgsz=d.imgsz,
                        conf_threshold=d.conf, iou_threshold=d.iou, device=d.device)


@app.post("/predict", response_model=PredictionOut)
async def predict(file: UploadFile = File(...), conf: float | None = ConfQuery) -> PredictionOut:
    out, _, _ = await _run(file, conf)
    return out


@app.post("/predict/batch", response_model=BatchOut)
async def predict_batch(files: list[UploadFile] = File(...),
                        conf: float | None = ConfQuery) -> BatchOut:
    if len(files) > settings.max_batch:
        raise HTTPException(413, f"at most {settings.max_batch} images per request")
    results = [(await _run(f, conf))[0] for f in files]
    return BatchOut(results=results, total_defects=sum(r.num_defects for r in results),
                    failed_images=sum(r.verdict == "FAIL" for r in results))


@app.post("/predict/image", responses={200: {"content": {"image/jpeg": {}}}},
          response_class=Response)
async def predict_image(file: UploadFile = File(...), conf: float | None = ConfQuery) -> Response:
    out, img, dets = await _run(file, conf)
    ok, buf = cv2.imencode(".jpg", DefectDetector.draw(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "could not encode output image")
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Num-Defects": str(out.num_defects), "X-Verdict": out.verdict,
                             "X-Inference-Ms": str(out.inference_ms)})
