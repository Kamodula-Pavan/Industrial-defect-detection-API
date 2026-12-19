"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path = field(default_factory=lambda: Path(
        os.getenv("MODEL_PATH", ROOT / "models" / "deeppcb_yolo11n.pt")))
    conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.40"))
    iou_threshold: float = float(os.getenv("IOU_THRESHOLD", "0.5"))
    imgsz: int = int(os.getenv("IMGSZ", "640"))
    device: str = os.getenv("DEVICE", "cpu")
    max_upload_mb: float = float(os.getenv("MAX_UPLOAD_MB", "10"))
    max_batch: int = int(os.getenv("MAX_BATCH", "16"))


settings = Settings()
