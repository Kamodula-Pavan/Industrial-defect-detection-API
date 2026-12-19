# Industrial Defect Detection API

[![CI](https://github.com/Kamodula-Pavan/Industrial-defect-detection-API/actions/workflows/ci.yml/badge.svg)](https://github.com/Kamodula-Pavan/Industrial-defect-detection-API/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![YOLO11](https://img.shields.io/badge/model-YOLO11n-purple)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A production-style service that finds **six types of PCB manufacturing defects** in
board images and returns their locations, types and a PASS/FAIL verdict over a REST API.
The detector is a **YOLO11n** model fine-tuned on the public
[DeepPCB](https://github.com/tangsanli5201/DeepPCB) dataset. It's packaged with
**FastAPI** and **Docker**, and covered by tests and CI.

![predictions](docs/predictions.jpg)

## Results (DeepPCB test set, 500 images, 3,140 defects)

| Metric | Value |
|---|---:|
| **mAP@0.5** | **0.952** |
| mAP@0.5:0.95 | 0.674 |
| DeepPCB protocol (IoU > 0.33, conf 0.40): precision / recall / **F-score** | 0.908 / 0.940 / **0.924** |
| CPU latency, 640×640, batch 1 (2-core x86 VM) | 70–80 ms median |

| Class | open | short | mousebite | spur | copper | pin-hole |
|---|---:|---:|---:|---:|---:|---:|
| AP@0.5 | 0.97 | 0.85 | 0.97 | 0.95 | 0.98 | 0.98 |
| F-score @ 0.40 | 0.95 | 0.83 | 0.96 | 0.93 | 0.96 | 0.90 |

The 0.40 confidence threshold was chosen on the validation split
([`scripts/tune_threshold.py`](scripts/tune_threshold.py)) before the test set was
scored. It raises the test F-score from 0.902 at the default 0.25 to 0.924. All numbers
are in [`results/metrics.json`](results/metrics.json).

**Weakest class: short.** Precision is 0.80, so some shorts are false alarms. A likely reason
is that shorts are long, thin bridges between conductors, so a box covering only part of
the bridge can miss the 0.33 IoU cut-off. Training at a higher resolution or longer would be the
first things to try.

**Learned vs rule-based.** On the same test set, the training-free
[golden-template pipeline](https://github.com/Kamodula-Pavan/ai-optical-inspection)
gets a with-class F-score of 0.841, versus 0.924 here. However, it needs a defect-free
reference image for every board and no labelled data. The two approaches complement
each other in a real AOI line.

<details>
<summary>Precision–recall curve, confusion matrix and training curves</summary>

![PR curve](docs/pr_curve_test.svg)
![confusion matrix](docs/confusion_matrix_test.svg)
![training curves](docs/training_curves.svg)

</details>

## API

| Method | Endpoint | Returns |
|---|---|---|
| `GET`  | `/health` | liveness and model status |
| `GET`  | `/model` | classes, thresholds, image size |
| `POST` | `/predict` | JSON detections and PASS/FAIL for one image |
| `POST` | `/predict/batch` | JSON for up to 16 images, plus a summary |
| `POST` | `/predict/image` | annotated JPEG (verdict in `X-Verdict` header) |

All `POST` endpoints accept an optional `?conf=0.4` to override the confidence threshold.
Interactive docs are at `http://localhost:8000/docs`.

```bash
curl -F "file=@tests/assets/pcb_defective.jpg" http://localhost:8000/predict
```

```json
{
  "filename": "pcb_defective.jpg",
  "width": 640,
  "height": 640,
  "num_defects": 9,
  "verdict": "FAIL",
  "defect_counts": {"copper": 2, "mousebite": 3, "open": 3, "spur": 1},
  "inference_ms": 94.0,
  "detections": [
    {"label": "copper", "class_id": 4, "confidence": 0.8643,
     "box": {"x1": 176.7, "y1": 191.8, "x2": 204.9, "y2": 218.0}},
    ...
  ]
}
```

## Quick start

**Docker**

```bash
git clone https://github.com/Kamodula-Pavan/Industrial-defect-detection-API.git
cd Industrial-defect-detection-API
docker compose up --build        # API on http://localhost:8000
```

**Local**

```bash
make install                     # CPU PyTorch + dependencies
make serve                       # uvicorn with reload
make test                        # 16 tests: API, data conversion and metrics
```

Configuration is through environment variables: `MODEL_PATH`, `CONF_THRESHOLD` (0.40),
`IOU_THRESHOLD` (0.5), `DEVICE` (`cpu` or `0`), `MAX_UPLOAD_MB` (10), `MAX_BATCH` (16).

## Reproduce training and evaluation

```bash
make data         # clone DeepPCB and convert it to YOLO format (900 train / 100 val / 500 test)
make train        # fine-tune yolo11n.pt (use --device 0 on a GPU)
python scripts/tune_threshold.py --data data/deeppcb_yolo/deeppcb.yaml   # pick threshold on val
make evaluate     # mAP + DeepPCB protocol + latency on test -> results/metrics.json
```

The reported model was trained for 22 epochs (2-hour budget) on a 2-core CPU
(`--hours 2.0 --device cpu`), starting from COCO-pretrained `yolo11n.pt`. The best
validation mAP@0.5 was 0.99. The per-epoch log is in
[`results/training_log.csv`](results/training_log.csv). A GPU would allow longer
schedules and a larger model (`yolo11s`), which is the most direct way to improve on
these numbers.

## Design notes

* **Data split.** I kept DeepPCB's official 1,000/500 split and held out a seeded 10% of
  the training images for validation, so the test set is never used for model selection.
* **Augmentation.** DeepPCB images are binarised, so hue and saturation jitter is off.
  Vertical and horizontal flips are on, because defect types don't depend on orientation.
* **Two metrics.** COCO mAP compares models. The DeepPCB protocol (IoU > 0.33 at a fixed
  confidence) reflects deployment, where one threshold has to be chosen.
* **Serving.** The model loads once at startup and stays warm. Inference runs in a thread
  pool behind a lock, so the event loop stays responsive. Uploads are checked for type,
  size and decodability before inference.
* **Container.** The image uses CPU-only PyTorch (about 1 GB smaller than the CUDA build),
  runs as a non-root user and has a health check. CI builds the image and smoke-tests
  `/predict`.

## Project layout

```
app/            FastAPI app, detector wrapper, schemas, settings
scripts/        prepare_deeppcb.py · train.py · tune_threshold.py · evaluate.py
models/         deeppcb_yolo11n.pt (trained weights, 5 MB)
results/        metrics.json, training_log.csv
tests/          API tests + unit tests, sample images
```

## Related

[AI Optical Inspection](https://github.com/Kamodula-Pavan/ai-optical-inspection) solves
the same task without training, using golden-template comparison and topology rules.

## Data & license

DeepPCB © Tang et al., MIT license. The sample images in `tests/assets/` come from it,
and its license is included there. Code © Pavan Kamodula, MIT license.
