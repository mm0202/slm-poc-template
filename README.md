# slm-poc-template

SLM（小規模言語モデル）の LoRA / QLoRA ファインチューニングから推論評価までを最小構成で検証するための PoC テンプレートです。

## 特徴

- **学習バックエンドの切替に対応**: 設定 YAML 1 行の変更で `unsloth`（高速学習）と `hf`（標準 Transformers + PEFT）を切り替え可能
- **Unsloth 非依存の評価環境（venv 分離）**: 学習用（`/opt/venv-train`）と評価用（`/opt/venv-eval`）の仮想環境を分離し、学習済み PEFT アダプタが標準環境でそのまま動作することを検証可能
- **Optuna ベースの HPO と可視化 UI**: 探索専用環境（`/opt/venv-hpo`）で学習・評価をサブプロセス隔離実行し、`optuna-dashboard` で試行推移と失敗ケースを可視化可能
- **ワンコマンド実行**: `Makefile` および VS Code タスクから、環境確認・ベースライン評価・学習・学習後評価・HPO 実行・最良設定昇格を一貫実行可能
- **納品用ロックファイル出力**: 学習・評価それぞれの依存バージョンを固定ファイル（`.lock`）として書き出し可能

## 前提環境

- NVIDIA GPU（CUDA 12.8 対応ドライバ）
- Docker / Docker Compose + NVIDIA Container Toolkit
- VS Code + Dev Containers 拡張機能（DevContainer 利用時）

> デフォルトの `.devcontainer/docker-compose.yml` では `device_ids: ["0"]`、`shm_size: "16gb"` を指定しています。環境に合わせて調整してください。

## クイックスタート

### 1. コンテナを起動する

VS Code でリポジトリを開き、コマンドパレットから **Dev Containers: Reopen in Container** を実行します（`postgres`・`train`・`optuna-dashboard` が自動起動し、`http://127.0.0.1:8080` で常駐します）。

Docker Compose を直接使う場合は以下で起動します。

```bash
docker compose -f .devcontainer/docker-compose.yml up -d
docker compose -f .devcontainer/docker-compose.yml exec train bash
```

### 2. 環境を確認する

GPU 認識と、`eval` 環境に `unsloth` が混入していないことを確認します。

```bash
make check
```

### 3. サンプル PoC を実行する

同梱のサンプル（問い合わせ文からの JSON 抽出タスク）で、ベースライン評価 → 学習 → 学習後評価を一括実行します。

```bash
make all
```

実行結果は `outputs/` 配下に出力されます。

- `outputs/eval_baseline.json` — 学習前のベースライン評価レポート
- `outputs/inquiry_json_extraction/<backend>/adapter/` — 標準 PEFT アダプタ
- `outputs/inquiry_json_extraction/<backend>/train_meta.json` — 学習時間・Peak VRAM・Loss 記録
- `outputs/eval_<backend>.json` — 学習後の評価レポート

## 主なコマンド

| コマンド | 用途 |
| :--- | :--- |
| `make check` | GPU・各仮想環境チェック |
| `make baseline` | 学習前ベースライン評価 |
| `make train` | LoRA / QLoRA 学習 |
| `make eval` | 学習後評価（Unsloth 非依存） |
| `make all` | `baseline` → `train` → `eval` 一括実行 |
| `make hpo` | Optuna によるハイパーパラメータ探索（`dev.jsonl` 使用） |
| `make hpo-promote` | 最良（または指定）試行の設定を通常 YAML へ昇格 |
| `make hpo-export` | Optuna Study DB のバックアップ出力（PostgreSQL ダンプ / SQLite 対応） |
| `make lock` | `docker/*.lock` の書き出し |
| `make lint` | Ruff による静的チェック（`.venv`） |
| `make typecheck` | Mypy（strict）による型チェック（`.venv`） |
| `make test` | Pytest による GPU 不要ユニットテスト実行（`.venv`） |
| `make qa` | `lint` → `typecheck` → `test` の一括実行 |

* 設定ファイルやバックエンドは引数で指定できます（`BACKEND` を指定すると `train` と `eval` の双方に反映され、省略時は設定 YAML の `backend` と `training.output_dir` から自動でパスが解決されます）。
  ```bash
  make all CONFIG=configs/sample_json_extraction.yaml BACKEND=hf
  ```
* VS Code の **Terminal > Run Task...** からも同等のタスク（`01`〜`09`）を実行できます。

## ディレクトリ構成

```text
.
├── .devcontainer/        # DevContainer / Docker Compose 設定
├── .vscode/              # VS Code タスク定義
├── configs/              # 実験設定 YAML・HPO 探索定義 YAML
├── data/                 # サンプル学習・開発(HPO)・評価データ（JSONL）
├── docker/               # train / eval / hpo 用 Dockerfile と依存定義
├── src/
│   ├── config_io.py      # YAML 読込・書出・バックエンド／パス解決
│   ├── hf_utils.py       # 量子化設定・精度 dtype・VRAM 計測（Unsloth 非依存）
│   ├── scoring.py        # 評価 JSONL 読込・厳格 JSON 採点・レポート集計
│   ├── model_loader.py   # unsloth / hf バックエンド切替ローダー
│   ├── train.py          # SFT 学習・アダプタ保存
│   ├── evaluate.py       # 推論評価・JSON レポート出力
│   └── hpo/              # Optuna HPO オーケストレータ（run / promote / export）
├── tests/                # ユニットテスト（GPU 不要の構造・振る舞い検証）
└── Makefile              # 実行コマンド集約
```

## ハイパーパラメータ最適化（HPO）

探索専用の独立仮想環境 `/opt/venv-hpo` を使い、`data/dev.jsonl` で目的関数を評価しながらハイパーパラメータ探索を行います（最終評価用の `data/eval.jsonl` へのリークを構造的に防止しています）。

### 1. HPO を実行する

```bash
# 全試行を実行（既定: configs/hpo_sample.yaml の n_trials=12）
make hpo

# 試行数を指定して実行（再開も同一 study_name なら自動継続）
make hpo N_TRIALS=2
```

- 各試行の成果物は `outputs/hpo/<study_name>/trial_<number>/` に隔離保存され、完了済み上位 `keep_top_k_adapters` 件以外のアダプタ重みは自動整理されます。
- Study DB は PostgreSQL（`postgres` サービス / Docker ボリューム `optuna_postgres_data`）に保存され、軽量テキスト Artifact（`trial_config.yaml`, `eval.json`, `failures.jsonl`, `error.log`）は Docker ボリューム `optuna_data`（`/opt/optuna/artifacts`）に保存されます。
- 探索空間やベース設定を変更したい場合は、同一 Study を延命せず `configs/hpo_sample.yaml` の `study_name` のバージョンを上げて実行してください。
- 接続先は環境変数 `OPTUNA_STORAGE_URL` で変更できます（既定: `postgresql+psycopg2://optuna:optuna@postgres:5432/optuna`）。

### 2. `optuna-dashboard` で探索結果を確認する

VS Code DevContainer で開いている場合、`optuna-dashboard` はコンテナ起動時に自動で立ち上がり常駐しているため、そのままブラウザで `http://127.0.0.1:8080` を開くと試行スコアの推移や `failures.jsonl` などの Artifact を確認できます。

ホスト側のターミナルから個別に起動・停止する場合は以下を実行します。

```bash
docker compose -f .devcontainer/docker-compose.yml up -d optuna-dashboard
```

停止時は以下を実行します。

```bash
docker compose -f .devcontainer/docker-compose.yml stop optuna-dashboard
```

### 3. 最良設定を昇格して最終評価・納品を行う

最良試行（または `TRIAL=<番号>`）のパラメータを通常の実験 YAML へ書き出し、Optuna 非依存の既存パイプラインで最終評価（`data/eval.jsonl`）とロックファイル出力を実行します。

```bash
make hpo-promote OUT=configs/best_from_hpo.yaml
make all CONFIG=configs/best_from_hpo.yaml
make lock
```

### 4. Optuna DB のバックアップを取り出す

ホスト側・リポジトリ配下へ Study DB バックアップ（PostgreSQL の場合は SQL ダンプ、SQLite の場合はオンラインスナップショット）を書き出す場合は `hpo-export` を使用します。

```bash
make hpo-export OUT=outputs/optuna/study_backup.sql
```

## 独自タスクへのカスタマイズ

1. **データを用意する**
   - 学習データ（`data/train.jsonl`）: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}` 形式
   - HPO 開発評価データ（`data/dev.jsonl`）: `{"system": "...", "input": "...", "expected": {...}}` 形式（`eval.jsonl` と非重複に分離）
   - 最終評価データ（`data/eval.jsonl`）: `{"system": "...", "input": "...", "expected": {...}}` 形式
2. **設定ファイルを作成する**
   - `configs/sample_json_extraction.yaml` を複製し、`backend`・`model.name`・`data`・`training` を変更します。
   - `backend: "unsloth"` 使用時に `export_merged_16bit: true` とすると、16bit マージモデル（`merged_16bit/`）も出力されます。
3. **評価ロジックを合わせる**
   - 出力スキーマや採点基準を変更する場合は `src/scoring.py` の `REQUIRED_KEYS` および `score_output()` を編集します。
   - 推論時の生成トークン上限を変更したい場合は、設定 YAML の `evaluation.max_new_tokens`（既定 `128`）または `src.evaluate` の `--max-new-tokens` を指定します。
   - `make eval` は設定 YAML の `training.output_dir` と実効 `backend` からアダプタパスとレポート名を自動解決します。

## 評価専用コンテナとロックファイルからの再現ビルド（オプション）

評価のみを切り出して実行する場合は、`eval` プロファイル（`docker/eval.Dockerfile`）を利用できます。

```bash
docker compose -f .devcontainer/docker-compose.yml --profile eval run --rm eval \
  python -m src.evaluate \
  --config configs/sample_json_extraction.yaml \
  --use-trained-adapter
```

`make lock` で書き出したロックファイル（`docker/requirements-train.lock` / `docker/requirements-eval.lock`）を使って納品・再現用イメージをビルドする場合は、`--build-arg` で要件ファイルパスを切り替えます（既定は各 `.in` ファイル）。

```bash
docker build -f docker/eval.Dockerfile \
  --build-arg EVAL_REQ_FILE=docker/requirements-eval.lock \
  -t slm-poc-eval:locked .
```

## 注意事項

- **ベースモデルのライセンス**: 本リポジトリのサンプル設定で指定している `Qwen/Qwen2.5-3B-Instruct` は Qwen Research License（研究・非商用向け）です。商用 PoC で利用する場合は、用途に適したライセンスのモデルへ変更してください。
- **キャッシュと出力**: Hugging Face のモデルキャッシュは既定で Docker ボリューム `hf_cache`（コンテナ内 `/opt/hf_cache`）に保存されます。`.devcontainer/.env` は任意ファイルであり、未作成でも既定値で起動できます。ホスト側のローカルパスを使う場合のみ `.devcontainer/.env.example` を `.devcontainer/.env` にコピーして `HF_CACHE_DIR` を設定してください（`.env` は `.gitignore` 対象）。学習成果物・評価レポートは `outputs/` に出力され、`.gitignore` 対象です。

## License

本テンプレートのコードは MIT License の下で公開しています（詳細は `LICENSE` を参照）。
実行時に取得するベースモデルおよび依存ライブラリには、それぞれの提供元ライセンスが適用されます。