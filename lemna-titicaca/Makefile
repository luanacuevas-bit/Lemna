.PHONY: install data baseline train evaluate report all test lint

PYTHON ?= python
ENABLE_UNET ?= 0

install:
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) run_pipeline.py --stage data

baseline:
	$(PYTHON) run_pipeline.py --stage baseline

train:
	$(PYTHON) run_pipeline.py --stage train $(if $(filter 1,$(ENABLE_UNET)),--enable-unet,)

evaluate:
	$(PYTHON) run_pipeline.py --stage evaluate

report:
	$(PYTHON) run_pipeline.py --stage report

all: data baseline train evaluate report

test:
	pytest -v

lint:
	ruff check src tests
