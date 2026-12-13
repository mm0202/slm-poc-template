CONFIG     ?= configs/sample_json_extraction.yaml
BACKEND    ?=
HPO_CONFIG ?= configs/hpo_sample.yaml
TRAIN_PY   := /opt/venv-train/bin/python
EVAL_PY    := /opt/venv-eval/bin/python
HPO_PY     := /opt/venv-hpo/bin/python
DEV_PY     ?= .venv/bin/python

.PHONY: check baseline train eval all lock hpo hpo-promote hpo-export lint typecheck test qa

# 環境・GPU チェック（train venv に optuna、eval venv に unsloth/optuna、hpo venv に ML ライブラリが未混入であることも確認）
check:
	nvidia-smi
	$(TRAIN_PY) -c "import importlib.util, torch, unsloth; assert importlib.util.find_spec('optuna') is None, 'train venv に optuna が混入しています'; print('[train] OK (optuna-free) | cuda:', torch.cuda.is_available())"
	$(EVAL_PY) -c "import importlib.util, torch; assert importlib.util.find_spec('unsloth') is None, 'eval venv に unsloth が混入しています'; assert importlib.util.find_spec('optuna') is None, 'eval venv に optuna が混入しています'; print('[eval] OK (unsloth-free, optuna-free) | cuda:', torch.cuda.is_available())"
	$(HPO_PY) -c "import importlib.util, optuna, psycopg2, yaml; assert importlib.util.find_spec('torch') is None, 'hpo venv に torch が混入しています'; assert importlib.util.find_spec('unsloth') is None, 'hpo venv に unsloth が混入しています'; print('[hpo] OK (ml-free) | optuna:', optuna.__version__, '| psycopg2:', psycopg2.__version__)"

# アダプタなしのベースライン評価
baseline:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--report outputs/eval_baseline.json

# LoRA / QLoRA 学習
train:
	$(TRAIN_PY) -m src.train \
		--config $(CONFIG) \
		$(if $(BACKEND),--backend $(BACKEND),)

# 学習後評価（unsloth-free venv）。BACKEND=unsloth|hf（省略時は CONFIG の backend）
eval:
	$(EVAL_PY) -m src.evaluate \
		--config $(CONFIG) \
		--use-trained-adapter \
		$(if $(BACKEND),--backend $(BACKEND),)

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

# コード品質検査・テスト（.venv）
lint:
	$(DEV_PY) -m ruff check src tests

typecheck:
	$(DEV_PY) -m mypy src tests

test:
	$(DEV_PY) -m pytest

qa: lint typecheck test