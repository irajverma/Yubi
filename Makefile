PYTHON ?= python
IMAGE_NAME ?= yubi-bond-engine:latest

.PHONY: run test bench serve docker-build docker-run

run:
	@if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		docker build -t $(IMAGE_NAME) . && docker run --rm $(IMAGE_NAME); \
	else \
		$(PYTHON) -m src.cli price --file data/sample_bonds.csv --curve data/sample_curve.csv; \
	fi

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) -m bench.benchmark

serve:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	docker build -t $(IMAGE_NAME) . && docker run --rm $(IMAGE_NAME)
