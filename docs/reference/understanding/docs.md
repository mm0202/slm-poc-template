docs for understanding

# `slm-poc-template` 学習ガイド：学習と評価を分離した LoRA PoC パイプラインの仕組み @2026/12/10 07:30 #checked

このドキュメントは、GitHub リポジトリ `mm0202/slm-poc-template`（`develop` ブランチ・PR #2 マージ後の最新実装時点）の全体構造と内部動作を理解するための学習資料です。機械学習・Python の基礎知識を前提とし、このリポジトリが採用する「学習環境と評価環境の分離」**、**「設定ファイルと LoRA パラメータの意味」**、**「3つの主要 Python スクリプトの連携」を単体で理解できる形で整理しています。

---

## 1. 全体構造：学習環境と評価環境を分離して移植性を検証する設計

`slm-poc-template` は、小型言語モデル（SLM：デフォルトは `Qwen/Qwen2.5-3B-Instruct`）に対する LoRA / QLoRA の教師ありファインチューニング（SFT）PoC を、再現性と納品性を保ちながら素早く回すための最小テンプレートです。

設計の核心は、**高速な学習に使う Unsloth 環境と、納品・運用を想定した Unsloth 非依存の標準 PEFT 評価環境を明確に分離している点**にあります。学習には Unsloth による省メモリ・高速化の恩恵を受けつつ、出力された LoRA アダプタが標準の `transformers` + `peft` 環境でそのまま動作することを評価工程で自動的に検証します。

| パス | 役割 |
| --- | --- |
| `docker/` | 学習・評価イメージと依存定義 |
| `.devcontainer/` | VS Code 開発コンテナ設定 |
| `Makefile` | 検証・学習・評価・ロック実行 |
| `configs/` | モデル・LoRA・学習パラメータ |
| `data/` | 学習用・評価用のサンプル JSONL |
| `src/` | ロード・学習・評価スクリプト |

* **`docker/train.Dockerfile`**: 開発・学習コンテナ（CUDA 12.8 / Python 3.12 / `uv 0.13.5`）内に、学習用の `/opt/venv-train` と評価用の `/opt/venv-eval` という**2つの独立した仮想環境**を構築します。
* **`docker/eval.Dockerfile`**: 評価のみを切り出して動かすための軽量ランタイムイメージです（`/opt/venv` 単一構成）。
* **`.devcontainer/` と `.vscode/tasks.json`**: GPU 割り当て・Hugging Face キャッシュ永続化・コンテナ起動時の権限調整（`post-create.sh` によるキャッシュ領域の再帰的 `chown`）と、VS Code から `Makefile` を呼び出すタスク定義を提供します。

---

## 2. 実行パイプライン：`Makefile` で疎通確認から納品準備までを一気通貫で回す

PoC の作業手順はすべて `Makefile` に集約されています。学習時は `TRAIN_PY`（`/opt/venv-train/bin/python`）、評価時は `EVAL_PY`（`/opt/venv-eval/bin/python`）を自動で使い分けます。

1. **`make check`（環境・分離検証）**
GPU 認識（`nvidia-smi`）に加え、学習用仮想環境で `unsloth` が読み込めること、かつ評価用仮想環境に `unsloth` が混入していないこと（`find_spec('unsloth') is None`）をアサーションで確認します。
2. **`make baseline`（学習前評価）**
アダプタを付けない素のベースモデルを `src/evaluate.py` で評価し、`outputs/eval_baseline.json` にベースライン指標を記録します。
3. **`make train`（LoRA / QLoRA 学習）**
`src/train.py` を実行し、学習済み LoRA アダプタと計測ログを `outputs/inquiry_json_extraction/<backend>/` に出力します。
4. **`make eval`（学習後評価）**
Unsloth 非依存の評価用仮想環境から `src/evaluate.py` を実行し、学習済みアダプタを装着した精度・速度・VRAM を `outputs/eval_<backend>.json` に記録します。`make all` を実行すると 2〜4 を一括実行できます。
5. **`make lock`（納品用ロックファイル出力）**
`uv pip freeze` を使い、学習用・評価用それぞれの仮想環境に実際にインストールされた全パッケージの厳密なバージョン一覧を `docker/requirements-train.lock` と `docker/requirements-eval.lock` に書き出します。

**`make lock` に関する現行仕様の注意点**

* `docker/requirements-*.in` はバージョン未固定（`unsloth>=2026.1` のみ下限指定）のため、動作確認後に `make lock` でスナップショットを残す運用を想定しています。
* ただし、現行の `docker/train.Dockerfile` および `docker/eval.Dockerfile` は `.lock` ではなく `.in` を参照しているため、生成したロックファイルを再構築に使うには Dockerfile 側の参照先切替や手動インストールが必要です。
* `uv pip freeze` は `.in` に書かれた `--extra-index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)` を出力しないため、`.lock` から再インストールする際は `--torch-backend=cu128` 等の指定を併用する必要があります。
* `make lock` は両方の仮想環境を持つ `train` コンテナ（DevContainer）内での実行が前提です。

---

## 3. サンプルデータセット：学習用と評価用で役割に合わせた JSONL 形式を使い分ける

デフォルトのサンプルタスクは「日本語の問い合わせ文を読み、指定スキーマ（`category`・`priority`・`summary`）の JSON のみを出力する情報抽出」です。学習用と評価用はともに JSON Lines 形式ですが、用途に合わせてデータ構造が異なります。

### `data/train.jsonl`（学習用・4件）

チャットモデルのファインチューニングで標準的な **`messages` 配列形式**（OpenAI / Hugging Face 互換）です。

* 各行に `system`（JSON のみ出力する指示）・`user`（問い合わせ文）・`assistant`（3キーすべてを含む模範 JSON 文字列）の3ロールを持ちます。
* 収録されている4件は `billing / high`、`bug / high`、`feature / low`、`billing / medium` で構成されており、評価データと文面が重複しない最小疎通確認データです。
* `src/train.py` は各行の `messages` をチャットテンプレートで1つのテキスト（`text` 列）に結合して学習します。現行実装では `assistant` 応答部分だけに損失計算を限定する設定（completion-only loss）は入っていないため、本格的に精度を詰める段階では調整候補になります。

### `data/eval.jsonl`（評価用・3件）

評価スクリプトが直接プロンプトを組み立てて採点しやすい**フラットな3キー構造**です。

* 各行に `system`（`train.jsonl` と同一指示）・`input`（テスト用の問い合わせ文）・`expected`（正解ラベル）を持ちます。
* 収録されている3件は `bug / high`、`billing / medium`、`feature / low` と、全3カテゴリ・3優先度を1件ずつ網羅します。
* 自由記述である `summary` は `expected` に含まれません。評価時は `summary` の内容一致ではなく、「JSON として構文が正しいか」「3キーがすべて存在するか」「`category` と `priority` が完全一致するか」で採点されます。

---

## 4. 設定ファイルと LoRA の仕組み：各パラメータの意味と学習・VRAM への影響

`configs/sample_json_extraction.yaml` は、`src/train.py` と `src/evaluate.py` の双方から `--config` で参照される共通設定ファイルです。

| パラメータ | 既定値 |
| --- | --- |
| `backend` | `unsloth`（または `hf`） |
| `model.name` | `Qwen/Qwen2.5-3B-Instruct` |
| `model.max_seq_length` | `1024` |
| `model.load_in_4bit` | `true` |
| `lora.r` / `lora.alpha` | `16` / `16` |
| `lora.dropout` | `0.0` |
| `per_device_train_batch_size` | `2` |
| `gradient_accumulation_steps` | `4` |
| `learning_rate` | `2.0e-4` |
| `max_steps` / `warmup_steps` | `30` / `5` |
| `export_merged_16bit` | `false` |

### LoRA アダプタと `r`・`alpha`・`learning_rate` の関係

**LoRA（Low-Rank Adaptation）アダプタ**とは、巨大なベースモデルの重み $W_0$ を凍結したまま、追加学習した差分だけを小さな低ランク行列 $A, B$ のペアとして切り出して保持する仕組みです。順伝播時には次の式で元の重みに加算されます。

$$W = W_0 + \frac{\alpha}{r} B A$$

* **ランク `r`（既定値 `16`）:** 低ランク行列 $A, B$ の内側次元数であり、アダプタの表現力・容量を決めます。元の線形層の形状が $(d_{\text{out}}, d_{\text{in}})$ のとき、追加パラメータ数は $r \times (d_{\text{in}} + d_{\text{out}})$ になります。`16` は PoC の定番値で、大きくすると表現力が増す一方、少量データでは過学習しやすくなります。
* **スケーリング係数 `alpha`（既定値 `16`）:** LoRA 側の出力を何倍にしてベースモデルへ足し込むかを決めます。`adamw_8bit` のような Adam 系オプティマイザでは 1 ステップあたりの更新量が勾配スケールで正規化されるため、実質的な重み変化量は $(\alpha / r) \times \text{learning\_rate}$ にほぼ比例し、`alpha` は学習率に近い効き方をします。
* **`learning_rate` との使い分け:** `learning_rate` が行列 $A, B$ 自体の最適化歩幅であるのに対し、`alpha` の本来の役割は **`r` を変えて実験する際に $\frac{\alpha}{r}$ の比率（1倍〜2倍など）を一定に保ち、学習率の再調整を省くこと**です。既定設定は $\frac{16}{16} = 1.0$（等倍）の安定寄り設定です。
* **`dropout: 0.0`:** ドロップアウトを無効にすることで、Unsloth の高速化パッチを最大限有効化するための推奨値になっています。

### `target_modules`（全7線形層）の役割と負荷への影響

既定設定では、モダンな Transformer ブロック（GQA + SwiGLU 構成）に含まれる**全7種類の線形射影層**を対象にしています。指定された各モジュールかつ**全 Transformer 層ごと**に、独立したランク `r` の行列 $A, B$ ペアが付加されます（たとえば 36 層のモデルなら `7 × 36 = 252` 個の独立したアダプタが学習されます）。

| モジュール群 | 行列サイズ | 負荷・容量比 |
| --- | --- | --- |
| `q_proj`, `o_proj` | 中 | 中 |
| `k_proj`, `v_proj` | 小 | 小 |
| `gate_proj`, `up_proj`, `down_proj` | 大 | 大 |

* **Attention 系 4層（文脈の参照・情報集約）:**
* `q_proj`（Query）：他トークンへ問い合わせるベクトルを生成
* `k_proj`（Key）：各トークンが持つ情報の見出しベクトルを生成
* `v_proj`（Value）：注目時に取り出される情報本体を生成
* `o_proj`（Output）：複数ヘッドの出力を統合して元の隠れ層次元へ戻す


* **MLP / SwiGLU 系 3層（特徴変換・知識や出力パターンの適用）:**
* `gate_proj`：中間次元へ写像し、活性化関数（SiLU）を通して特徴の通過量を制御
* `up_proj`：中間次元へ拡張し、`gate_proj` の出力と要素積で非線形変換を実行
* `down_proj`：高次元の中間表現を元の隠れ層次元へ圧縮して戻す


* **負荷と精度のトレードオフ:**
* Qwen2.5 などはメモリ効率化のために GQA（Grouped-Query Attention）を採用しており、KV ヘッド数が少ないため `k_proj` / `v_proj` の次元は小さくなります。
* 一方、MLP 3層は中間次元が隠れ層次元の数倍あるため、**全7層に LoRA を入れた場合の追加パラメータ数・演算負荷・アダプタファイル容量の大半は MLP 3層が占めます**。
* Attention のみに絞るより全7層を対象にしたほうが JSON 抽出のような厳密な出力形式の矯正力・精度が安定しやすく、QLoRA や Unsloth でも推奨されています。VRAM や速度を抑えたい場合は、まず `r` を `16` → `8` へ下げ、それでも厳しい場合に MLP 3層を外す順序がセオリーです。



### 系列長とバッチサイズ

* **`max_seq_length: 1024`**: 1サンプルあたりで扱う最大トークン長（プロンプト＋応答の合計）です。超えた分は切り詰められます。大きくするほど VRAM 消費が増えるため、短文の問い合わせ処理向けに軽量な値に抑えられています。
* **実効バッチサイズ `8`**: GPU 1枚に同時投入するマイクロバッチサイズ `per_device_train_batch_size: 2` と、勾配をためてから重みを更新する回数 `gradient_accumulation_steps: 4` の積（`2 × 4 = 8`）が、単一 GPU での1ステップあたりの処理サンプル数になります。VRAM 消費を増やさずに学習の安定性を確保する構成です。

---

## 5. コア実装の動作フロー：3つの Python スクリプトの連携

`src/` 配下は、モデルロード（`model_loader.py`）、学習（`train.py`）、評価（`evaluate.py`）の3ファイルに責務が分離されています。

### 5.1 `src/model_loader.py`：バックエンド切替と勾配チェックポインティング

YAML の `backend` に応じてベースモデルとトークナイザを読み込み、LoRA を適用する単一関数 `load_model_and_tokenizer(cfg)` を提供します。

* **遅延インポートによる副作用分離:** `unsloth` や `transformers` / `peft` のインポートを `if backend == ...:` 分岐内に閉じ込めています。これにより `backend: "hf"` 実行時に Unsloth パッチが誤って適用されるのを防ぎます。
* **共通フォールバック:** `tokenizer.pad_token` が未定義のモデルでもバッチ学習でエラーにならないよう、`eos_token` を補完します。

| 項目 | `unsloth` | `hf` |
| --- | --- | --- |
| 計算型（dtype） | 自動判定（`None`） | `bfloat16` 固定 |
| 勾配チェックポインティング | 常時有効（独自版） | 4bit 時のみ有効 |
| `max_seq_length` 適用位置 | ロード時にも適用 | `train.py` 側のみ |

**勾配チェックポインティング（Gradient Checkpointing）の仕組み**

通常の学習では逆伝播のために全層の順伝播の中間出力（アクティベーション）を VRAM に保持する必要があり、層数や系列長が増えると重み本体より VRAM を圧迫します。勾配チェックポインティングは、順伝播では一部の区切り（チェックポイント）の出力のみを残して他を破棄し、逆伝播時に直前のチェックポイントから再計算して勾配を得る手法です。

| 指標 | 通常学習 | チェックポインティング有効時 |
| --- | --- | --- |
| 中間出力の VRAM | $O(L)$ | $O(\sqrt{L})$ 程度へ削減 |
| 1ステップの計算時間 | 1.0x | 約 1.2x 〜 1.3x |
| 勾配・学習結果 | 基準 | 数学的に同一 |

* `backend: "unsloth"` では `use_gradient_checkpointing="unsloth"` が指定され、チェックポイント自体を非同期で CPU メモリへ逃がすスマートオフロードにより標準実装よりさらに省 VRAM 化されます。
* `backend: "hf"` では `load_in_4bit: true` 時に呼ばれる `prepare_model_for_kbit_training` の内部で標準の PyTorch 実装が有効になります（`load_in_4bit: false` の場合は無効）。

### 5.2 `src/train.py`：SFT の実行と PEFT アダプタ＋トークナイザの保存

1. **インポート順序の保証:** Unsloth の最適化パッチを確実に適用するため、最初に `load_model_and_tokenizer(cfg)` を呼び出し、その後に `torch`・`datasets`・`trl` をインポートします。
2. **学習と計測:** `data.train_path` の各 `messages` をチャットテンプレートで `text` 列へ変換し、`trl` の `SFTConfig` / `SFTTrainer` で学習します。オプティマイザは省メモリな `adamw_8bit`、精度型は GPU の対応状況に応じて `bf16` / `fp16` を自動切替します。PoC 向けに高速・シンプルに保つため、途中チェックポイント保存（`save_strategy="no"`）と外部ロガー（`report_to="none"`）は無効化されています。
3. **成果物出力:** `outputs/<output_dir>/<backend>/` 配下に以下を保存します。
* **`adapter/`**: 標準 PEFT 形式の LoRA アダプタ（`adapter_model.safetensors`, `adapter_config.json`）と**トークナイザ**。
* **`merged_16bit/`**: `export_merged_16bit: true` かつ `backend: "unsloth"` の場合のみ生成される 16bit マージ済みモデル（vLLM 等での推論サーバー展開向け）。
* **`train_meta.json`**: `backend`、`model`、`train_loss`、`elapsed_sec`、最大 VRAM 使用量（`peak_vram_gb`）、`adapter_dir` を記録。



**トークナイザの役割と `adapter/` へ同梱保存する理由**

**トークナイザ**は人間が読むテキストと LLM が計算する整数列（トークン ID）を相互変換する変換器であり、①エンコード（文字列 → トークン ID 列）、②デコード（トークン ID 列 → 文字列）、③チャットテンプレートによる特殊トークン付き書式への整形、の3役を担います。学習時に行った `pad_token` の補完やテンプレート設定を評価・推論時にも完全に一致させるため、`model.save_pretrained()` と同じ `adapter/` ディレクトリに `tokenizer.save_pretrained()` で保存しています。

### 5.3 `src/evaluate.py`：Unsloth 非依存環境での推論と厳格な JSON 採点

`unsloth` を一切インポートせず、標準の `transformers` + `peft` のみでベースライン（`--adapter` 省略時）と学習済みアダプタ（`--adapter` 指定時）を同一条件で評価します。

1. **モデル・トークナイザ読込:** `load_in_4bit` 設定に従い `BitsAndBytesConfig`（NF4・二重量子化・`bfloat16`）でベースモデルを読み込み、`--adapter` 指定時は `PeftModel.from_pretrained()` でアダプタを装着します。トークナイザもアダプタ指定時は `adapter_path` 側から読み込みます。
2. **テンソル化・GPU 転送・推論:**
チャットテンプレート（`add_generation_prompt=True`）を適用した文字列 `prompt` に対し、次の1行で推論入力を準備します。
```python
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

```


`tokenizer(prompt, return_tensors="pt")` は文字列を `input_ids` と `attention_mask` からなる PyTorch テンソル（CPU 上）へ変換し、`.to(model.device)` でモデルと同じデバイス（通常は GPU）へ転送します。続けて `model.generate(**inputs, max_new_tokens=128, do_sample=False, ...)` で決定的なグリーディ生成を実行し、入力トークン長（`inputs["input_ids"].shape[1]`）以降を切り出してデコードします。
3. **厳格な JSON 採点と失敗ログ出力:**
生成文字列を `json.loads(raw_text.strip())` で直接パースします。Markdown のコードフェンス（````json`）や前置き文が付いた場合は即座に不正 JSON と判定し、「JSON のみを出力する」指示の遵守度を厳密に測ります。

| 出力レポート指標 | 計測内容 |
| --- | --- |
| `valid_json_rate` | JSON（dict）パース成功率 |
| `schema_ok_rate` | 必須3キーの存在率 |
| `category_acc` | `category` 一致率 |
| `priority_acc` | `priority` 一致率 |
| `exact_match_rate` | 両項目の完全一致率 |
| `avg_latency_sec` | 1件あたり平均推論時間（秒） |
| `peak_vram_gb` | 推論時ピーク VRAM（GB） |

`exact_match` が外れたサンプルはすべて `failures` 配列に入力・正解・生出力（`raw_output`）・スコア詳細が記録されるため、JSON 構文崩れなのか分類誤りなのかを即座にエラー分析できます。

---

## 6. 実践・拡張時に押さえておくべき現行実装の前提と注意点

このテンプレートを自身の PoC タスクへ転用・拡張する際は、現行コード（`develop` ブランチ時点）の次の仕様を前提として把握しておく必要があります。

* **サンプルデータは疎通確認専用:** `data/train.jsonl`（4件）・`data/eval.jsonl`（3件）は最小ダミーデータです。既定の `max_steps: 30`・実効バッチサイズ `8` では同じ4件を繰り返し学習する挙動になるため、実案件では業務データに差し替えます。
* **GPU および `bfloat16` 利用が前提:** `src/train.py` は CUDA 非利用時に `fp16=True` となりエラーになる可能性があり、`src/evaluate.py` と `src/model_loader.py`（`hf` 時）は `torch_dtype=torch.bfloat16` 固定です。`bfloat16` 非対応 GPU や CPU で動かす場合は型設定の調整が必要です。
* **`export_merged_16bit` は `unsloth` 限定:** `configs/sample_json_extraction.yaml` で `export_merged_16bit: true` にしても、`backend: "hf"` の場合はマージ書き出しは実行されずスキップされます（エラーにもなりません）。
* **設定値と `Makefile` のパス連動:** `configs/sample_json_extraction.yaml` の `experiment_name` は現行コードでは参照されないメタ情報です。また `Makefile` の `eval` ターゲットはアダプタパスに `outputs/inquiry_json_extraction/$(BACKEND)/adapter` を直接記述しているため、YAML 側の `training.output_dir` を変更した場合は `Makefile` 側も合わせて修正する必要があります。
* **評価時のバッチ推論と他モデル差し替え:** `src/evaluate.py` は1件ずつの逐次推論のため、数千件規模の評価データではバッチ化を検討する余地があります。また、Llama 系など別モデルへ差し替える際は、`apply_chat_template(..., tokenize=False)` の後に `tokenizer(prompt, ...)` を呼ぶ箇所で BOS トークンが二重付与されるのを防ぐため、`add_special_tokens=False` の明示を検討すると安全です。