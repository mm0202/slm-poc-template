CONFIG     ?= configs/sample_json_extraction.yaml
BACKEND    ?= unsloth
HPO_CONFIG ?= configs/hpo_sample.yaml
TRAIN_PY   := /opt/venv-train/bin/python
EVAL_PY    := /opt/venv-eval/bin/python
HPO_PY     := /opt/venv-hpo/bin/python

.PHONY: check baseline train eval all lock hpo hpo-promote hpo-export

# 環境・GPU チェック（eval venv に unsloth/optuna、hpo venv に ML ライブラリが未混入であることも確認）
check:
	nvidia-smi
	$(TRAIN_PY) -c "import torch, unsloth; print('[train] OK | cuda:', torch.cuda.is_available())"
	$(EVAL_PY) -c "import importlib.util, torch; assert importlib.util.find_spec('unsloth') is None, 'unsloth leaked into eval venv!'; assert importlib.util.find_spec('optuna') is None, 'optuna leaked into eval venv!'; print('[eval] OK (unsloth-free, optuna-free) | cuda:', torch.cuda.is_available())"
	$(HPO_PY) -c "import importlib.util, optuna, psycopg2, yaml; assert importlib.util.find_spec('torch') is None, 'torch leaked into hpo venv!'; assert importlib.util.find_spec('unsloth') is None, 'unsloth leaked into hpo venv!'; print('[hpo] OK (ml-free) | optuna:', optuna.__version__, '| psycopg2:', psycopg2.__version__)"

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

# ハイパーパラメータ探索（Optuna）
hpo:
	$(HPO_PY) -m src.hpo run \
		--hpo-config $(HPO_CONFIG) \
		$(if $(N_TRIALS),--n-trials $(N_TRIALS),)

# 最良（または指定）試行を通常 YAML へ昇格
hpo-promote:
	$(HPO_PY) -m src.hpo promote \
		--hpo-config $(HPO_CONFIG) \
		--out $(or $(OUT),configs/best_from_hpo.yaml) \
		$(if $(TRIAL),--trial-number $(TRIAL),)

# Optuna Study DB のバックアップ（PostgreSQL ダンプ / SQLite スナップショット）を出力
hpo-export:
	$(HPO_PY) -m src.hpo export \
		--out $(or $(OUT),outputs/optuna/study_backup.sql)