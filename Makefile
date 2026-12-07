CONFIG  ?= configs/sample_json_extraction.yaml
BACKEND ?= unsloth
TRAIN_PY := /opt/venv-train/bin/python
EVAL_PY  := /opt/venv-eval/bin/python

.PHONY: check baseline train eval all lock

# 環境・GPU チェック（eval venv に unsloth が混入していないことも確認）
check:
	nvidia-smi
	$(TRAIN_PY) -c "import torch, unsloth; print('[train] OK | cuda:', torch.cuda.is_available())"
	$(EVAL_PY) -c "import importlib.util, torch; assert importlib.util.find_spec('unsloth') is None, 'unsloth leaked into eval venv!'; print('[eval] OK (unsloth-free) | cuda:', torch.cuda.is_available())"

# アダプタなしのベースライン評価
baseline:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--report outputs/eval_baseline.json

# LoRA / QLoRA 学習
train:
	$(TRAIN_PY) -m src.train \
		--config $(CONFIG)

# 学習後評価（unsloth-free venv）。BACKEND=unsloth|hf
eval:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--adapter outputs/inquiry_json_extraction/$(BACKEND)/adapter \
		--report outputs/eval_$(BACKEND).json

# PoC パイプライン一括実行
all: baseline train eval

# 納品用ロックファイル出力
lock:
	uv pip freeze --python $(TRAIN_PY) > docker/requirements-train.lock
	uv pip freeze --python $(EVAL_PY) > docker/requirements-eval.lock
	ls -lh docker/*.lock


# 納品用ロックファイル出力
lock:
	uv pip freeze --python $(TRAIN_PY) > docker/requirements-train.lock
	uv pip freeze --python $(EVAL_PY) > docker/requirements-eval.lock
	ls -lh docker/*.lock