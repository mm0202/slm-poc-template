CONFIG ?= configs/sample_json_extraction.yaml
TRAIN_PY := /opt/venv-train/bin/python
EVAL_PY  := /opt/venv-eval/bin/python

.PHONY: baseline train eval all

baseline:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--report outputs/eval_baseline.json

train:
	$(TRAIN_PY) -m src.train \
		--config $(CONFIG)

eval:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--adapter outputs/inquiry_json_extraction/unsloth/adapter \
		--report outputs/eval_unsloth.json

all: baseline train eval