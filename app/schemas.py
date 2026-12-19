from __future__ import annotations

from pydantic import BaseModel, Field


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    label: str = Field(examples=["short"])
    class_id: int
    confidence: float = Field(ge=0, le=1)
    box: Box


class PredictionOut(BaseModel):
    filename: str | None
    width: int
    height: int
    num_defects: int
    verdict: str = Field(description="PASS if no defect is found, otherwise FAIL",
                         examples=["FAIL"])
    defect_counts: dict[str, int]
    inference_ms: float
    detections: list[DetectionOut]


class BatchOut(BaseModel):
    results: list[PredictionOut]
    total_defects: int
    failed_images: int


class HealthOut(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoOut(BaseModel):
    weights: str
    classes: dict[int, str]
    imgsz: int
    conf_threshold: float
    iou_threshold: float
    device: str
