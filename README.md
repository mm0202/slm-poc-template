# slm-poc-template

SLM（小規模言語モデル）の LoRA / QLoRA ファインチューニングから推論評価までを最小構成で検証するための PoC テンプレートです。

## 特徴

- **学習バックエンドの切替に対応**: 設定 YAML 1 行の変更で `unsloth`（高速学習）と `hf`（標準 Transformers + PEFT）を切り替え可能
- **Unsloth 非依存の評価環境（venv 分離）**: 学習用（`/opt/venv-train`）と評価用（`/opt/venv-eval`）の仮想環境を分離し、学習済み PEFT アダプタが標準環境でそのまま動作することを検証可能
- **ワンコマンド実行**: `Makefile` および VS Code タスクから、環境確認・ベースライン評価・学習・学習後評価を一貫実行可能
- **納品用ロックファイル出力**: 学習・評価それぞれの依存バージョンを固定ファイル（`.lock`）として書き出し可能

## 前提環境

- NVIDIA GPU（CUDA 12.8 対応ドライバ）
- Docker / Docker Compose + NVIDIA Container Toolkit
- VS Code + Dev Containers 拡張機能（DevContainer 利用時）

> デフォルトの `.devcontainer/docker-compose.yml` では `device_ids: ["0"]`、`shm_size: "16gb"` を指定しています。環境に合わせて調整してください。

## クイックスタート

### 1. コンテナを起動する

VS Code でリポジトリを開き、コマンドパレットから **Dev Containers: Reopen in Container** を実行します。

Docker Compose を直接使う場合は以下で起動します。

```bash
docker compose -f .devcontainer/docker-compose.yml up -d train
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
| `make lock` | `docker/*.lock` の書き出し |

* 設定ファイルやバックエンドは引数で指定できます。
  ```bash
  make all CONFIG=configs/sample_json_extraction.yaml BACKEND=hf
  ```
* VS Code の **Terminal > Run Task...** からも同等のタスク（`01`〜`06`）を実行できます。

## ディレクトリ構成

```text
.
├── .devcontainer/        # DevContainer / Docker Compose 設定
├── .vscode/              # VS Code タスク定義
├── configs/              # 実験設定 YAML
├── data/                 # サンプル学習・評価データ（JSONL）
├── docker/               # train / eval 用 Dockerfile と依存定義
├── src/
│   ├── model_loader.py   # unsloth / hf バックエンド切替ローダー
│   ├── train.py          # SFT 学習・アダプタ保存
│   └── evaluate.py       # 推論評価・JSON レポート出力
└── Makefile              # 実行コマンド集約
```

## 独自タスクへのカスタマイズ

1. **データを用意する**
   - 学習データ（`data/train.jsonl`）: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}` 形式
   - 評価データ（`data/eval.jsonl`）: `{"system": "...", "input": "...", "expected": {...}}` 形式
2. **設定ファイルを作成する**
   - `configs/sample_json_extraction.yaml` を複製し、`backend`・`model.name`・`data`・`training` を変更します。
   - `backend: "unsloth"` 使用時に `export_merged_16bit: true` とすると、16bit マージモデル（`merged_16bit/`）も出力されます。
3. **評価ロジックを合わせる**
   - 出力スキーマや採点基準を変更する場合は `src/evaluate.py` の `REQUIRED_KEYS` および `score_output()` を編集します。
   - `training.output_dir` を変更した場合は、`Makefile` 内 `eval` ターゲットの `--adapter` パスも合わせて変更してください。

## 評価専用コンテナ（オプション）

評価のみを切り出して実行する場合は、`eval` プロファイル（`docker/eval.Dockerfile`）を利用できます。

```bash
docker compose -f .devcontainer/docker-compose.yml --profile eval run --rm eval \
  python -m src.evaluate \
  --config configs/sample_json_extraction.yaml \
  --adapter outputs/inquiry_json_extraction/unsloth/adapter \
  --report outputs/eval_unsloth.json
```

## 注意事項

- **ベースモデルのライセンス**: 本リポジトリのサンプル設定で指定している `Qwen/Qwen2.5-3B-Instruct` は Qwen Research License（研究・非商用向け）です。商用 PoC で利用する場合は、用途に適したライセンスのモデルへ変更してください。
- **キャッシュと出力**: Hugging Face のモデルキャッシュは Docker ボリューム `hf_cache` に保存されます。学習成果物・評価レポートは `outputs/` に出力され、`.gitignore` 対象です。

## License

本テンプレートのコードは MIT License の下で公開しています（詳細は `LICENSE` を参照）。
実行時に取得するベースモデルおよび依存ライブラリには、それぞれの提供元ライセンスが適用されます。