DATA ?= data/deeppcb_yolo

.PHONY: install data train evaluate serve test lint docker

install:
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements-dev.txt

data:
	git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB || true
	python scripts/prepare_deeppcb.py --src data/DeepPCB/PCBData --dst $(DATA)

train:
	python scripts/train.py --data $(DATA)/deeppcb.yaml

evaluate:
	python scripts/evaluate.py --data $(DATA)/deeppcb.yaml --weights models/deeppcb_yolo11n.pt

serve:
	uvicorn app.main:app --reload --port 8000

test:
	pytest

lint:
	ruff check .

docker:
	docker build -t defect-api .
