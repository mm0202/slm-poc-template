figs for understanding

# SLM（小規模言語モデル）PoCテンプレート全体像 @2026/12/10 07:23 #reviewed

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": true}, 'theme': 'base', 'themeVariables': {'fontSize': '18px', 'fontFamily': 'sans-serif', 'primaryTextColor': '#111827', 'lineColor': '#475569'}}}%%
flowchart TD
    subgraph OVERVIEW ["主題・前提（mm0202/slm-poc-template / develop）"]
        direction TB
        GOAL["SLM（小規模言語モデル）PoCテンプレート全体像<br/>目的：LoRA/QLoRA微調整とJSON出力評価の再現<br/>設計核：学習環境と評価環境を分離し標準PEFT形式で検証"]
    end

    subgraph INFRA ["1. 実行基盤（Docker / DevContainer / CUDA 12.8・uv 0.13.5）"]
        direction TB
        DOCKER["コンテナ分離構成（.devcontainer/docker-compose.yml）<br/>・trainサービス：/opt/venv-train と /opt/venv-eval を分離構築<br/>・evalサービス（profile: eval）：Unsloth非依存の独立評価コンテナ<br/>・共有：/workspace、hf_cache（モデルキャッシュ）、GPU(0)"]
        CHECK["01. 環境検証（make check）<br/>・nvidia-smi でGPU認識確認<br/>・venv-train の unsloth 動作確認<br/>・venv-eval に unsloth が未混入であることを検証"]
        DOCKER --> CHECK
    end

    subgraph INPUTS ["2. 入力（設定・タスクデータ）"]
        direction TB
        CFG["設定YAML（configs/sample_json_extraction.yaml）<br/>・モデル：Qwen2.5-3B-Instruct（4bit量子化）<br/>・backend切替：unsloth または hf<br/>・LoRA設定（r=16, alpha=16, 7線形層）・学習ステップ等"]
        DATA["サンプルデータ（問い合わせ文→JSON抽出）<br/>・data/train.jsonl（学習用：messagesチャット形式）<br/>・data/eval.jsonl（評価用：system / input / expected）"]
        CFG ~~~ DATA
    end

    subgraph ENTRY ["3. 操作窓口（VS Code Tasks → Makefile）"]
        direction TB
        MAKE["実行コマンド統一（.vscode/tasks.json → Makefile）<br/>02: make baseline（学習前評価） / 03: make train（学習）<br/>04: make eval（学習後評価） / 05: make all（02→03→04一括）<br/>06: make lock（納品用ロックファイル出力）"]
    end

    subgraph TRAIN_STAGE ["4. 学習フェーズ【/opt/venv-train（trainコンテナ）】"]
        direction TB
        LOADER["モデル読込（src/model_loader.py）<br/>※Unslothパッチ順序保持のためtrl読込前に実行<br/>・unsloth：FastLanguageModel + 専用勾配チェックポイント<br/>・hf：Transformers + NF4 4bit量子化 + PEFT"]
        TRAIN["教師あり微調整 SFT（src/train.py）<br/>チャットテンプレート適用 → trl.SFTTrainer<br/>（adamw_8bit / bf16・fp16自動切替）"]
        TRAIN_OUT["学習成果物（outputs/inquiry_json_extraction/{backend}/）<br/>・adapter/：標準PEFTアダプタ＆トークナイザ（Unsloth非依存）<br/>・train_meta.json：Loss・所要時間・最大VRAM<br/>・merged_16bit/：16bitマージモデル（任意・unsloth時のみ）"]
        LOADER --> TRAIN --> TRAIN_OUT
    end

    subgraph EVAL_STAGE ["5. 評価フェーズ【/opt/venv-eval（Unsloth非依存）】"]
        direction TB
        EVAL_LOAD["評価モデル構築（src/evaluate.py）<br/>Transformers + NF4 4bit + PEFT のみで実行<br/>・02 baseline時：ベースモデル単体で推論<br/>・04 eval時：学習済み標準PEFTアダプタを結合"]
        EVAL_RUN["決定的推論＆自動採点（do_sample=False）<br/>・JSON妥当率 / 必須3キー充足率（category・priority・summary）<br/>・category / priority一致率・完全一致率<br/>・平均遅延・最大VRAM・失敗ケース詳細"]
        EVAL_OUT["評価レポート出力（outputs/）<br/>・eval_baseline.json（学習前）<br/>・eval_{backend}.json（学習後・精度比較用）"]
        EVAL_LOAD --> EVAL_RUN --> EVAL_OUT
    end

    subgraph DELIVERY ["6. 納品・再現性管理（06: make lock）"]
        direction TB
        LOCK["依存パッケージ固定（uv pip freeze）<br/>・docker/requirements-train.lock（学習環境）<br/>・docker/requirements-eval.lock（評価環境）"]
    end

    GOAL ~~~ DOCKER
    CHECK -->|"検証済み環境で実行"| MAKE
    CFG -->|"実験・モデル設定"| MAKE
    DATA -->|"学習・評価データ"| MAKE
    MAKE -->|"03: make train（venv-train）"| LOADER
    MAKE -->|"02: make baseline（アダプタなし）"| EVAL_LOAD
    TRAIN_OUT -->|"04: make eval（標準PEFTアダプタ渡し）"| EVAL_LOAD
    EVAL_OUT -.->|"PoC検証完了後：06 make lock"| LOCK

    classDef header fill:#1e293b,stroke:#0f172a,color:#ffffff,stroke-width:2px
    classDef infra fill:#f1f5f9,stroke:#64748b,color:#111827,stroke-width:1.5px
    classDef input fill:#eff6ff,stroke:#3b82f6,color:#111827,stroke-width:1.5px
    classDef entry fill:#fefce8,stroke:#ca8a04,color:#111827,stroke-width:1.5px
    classDef train fill:#f0fdf4,stroke:#16a34a,color:#111827,stroke-width:1.5px
    classDef eval fill:#faf5ff,stroke:#9333ea,color:#111827,stroke-width:1.5px
    classDef delivery fill:#fff7ed,stroke:#ea8a0c,color:#111827,stroke-width:1.5px

    class GOAL header
    class DOCKER,CHECK infra
    class CFG,DATA input
    class MAKE entry
    class LOADER,TRAIN,TRAIN_OUT train
    class EVAL_LOAD,EVAL_RUN,EVAL_OUT eval
    class LOCK delivery
```

# SLM(小規模言語モデル) LoRA/QLoRA PoC の環境分離・バックエンド切替・内部処理フロー @2026/12/10 13:44 #reviewed

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": true}, 'theme': 'base', 'themeVariables': { 'fontSize': '45px', 'fontFamily': 'sans-serif' }}}%%
flowchart TD
    Title["<b>slm-poc-template (develop)</b><br/>SLM(小規模言語モデル) LoRA/QLoRA PoC の<br/>環境分離・バックエンド切替・内部処理フロー<br/>サンプル題材: Qwen2.5-3B-Instruct による問い合わせJSON抽出"]

    subgraph EnvGuard["1. 実行環境の隔離と混入防止 (Docker / CUDA 12.8 / uv 0.13.5 / Python 3.12)"]
        direction TB
        VenvCheck["<b>make check による事前検証</b><br/>GPU確認(nvidia-smi) と両仮想環境の健全性チェック<br/>評価用venvに unsloth が未混入であることを assert で保証"]
        TrainVenv["<b>学習用仮想環境: /opt/venv-train</b><br/>unsloth (2026.1以上) / trl / transformers / peft / bitsandbytes<br/>高速学習と標準学習の両バックエンドに対応"]
        EvalVenv["<b>評価用仮想環境: /opt/venv-eval</b><br/>transformers / peft / bitsandbytes のみ (Unsloth非依存)<br/>独立起動用の軽量 docker/eval.Dockerfile も別途用意"]
        VenvCheck --> TrainVenv
        VenvCheck --> EvalVenv
    end

    YamlCfg["<b>2. 共通設定YAML (configs/sample_json_extraction.yaml)</b><br/>・backend: unsloth または hf を1行で切替<br/>・model: Qwen/Qwen2.5-3B-Instruct (4bit量子化 / max_seq_length=1024)<br/>・lora: r=16, alpha=16, 対象7層 (q/k/v/o/gate/up/down_proj)<br/>・training: max_steps=30, lr=2e-4, export_merged_16bit=false"]

    subgraph TrainFlow["3. 学習フェーズ: src/train.py (/opt/venv-train で実行)"]
        direction TB
        ImportOrder["<b>① パッチ適用順序の制御 (src/train.py)</b><br/>Unslothの内部パッチを正しく効かせるため<br/>datasets / trl のインポート前に model_loader を実行"]
        BackendBranch{"<b>② バックエンド分岐</b><br/>src/model_loader.py<br/>cfg.backend"}
        UnslothPath["<b>backend = unsloth (高速化)</b><br/>FastLanguageModel.from_pretrained<br/>+ get_peft_model<br/>(use_gradient_checkpointing='unsloth')"]
        HfPath["<b>backend = hf (標準フォールバック)</b><br/>AutoModelForCausalLM (4bit時はNF4/double_quant/bf16)<br/>+ prepare_model_for_kbit_training<br/>+ LoraConfig / get_peft_model"]
        TrainData["<b>学習データ (data/train.jsonl)</b><br/>会話形式 (messages: system / user / assistant)"]
        PadFix["<b>③ トークナイザ補正・データ整形</b><br/>pad_token 未設定時は eos_token を補完<br/>apply_chat_template(add_generation_prompt=False)"]
        SFTTrain["<b>④ SFTTrainer によるLoRA/QLoRA学習</b><br/>trl.SFTTrainer (optim='adamw_8bit', bf16/fp16自動選択)<br/>学習時間・ピークVRAM・train_loss を計測"]
        SaveArtifacts["<b>⑤ 学習成果物の保存</b><br/>・標準PEFTアダプタ(差分重み) & トークナイザ:<br/>  outputs/inquiry_json_extraction/{backend}/adapter/<br/>・学習メタ情報: train_meta.json<br/>・任意(unsloth + export_merged_16bit=true時): merged_16bit/"]

        ImportOrder --> BackendBranch
        BackendBranch -->|"unsloth"| UnslothPath
        BackendBranch -->|"hf"| HfPath
        UnslothPath --> PadFix
        HfPath --> PadFix
        TrainData --> PadFix
        PadFix --> SFTTrain
        SFTTrain --> SaveArtifacts
    end

    subgraph Bridge["4. Unsloth依存を断つ疎結合インターフェース"]
        direction TB
        PeftAdapter["<b>標準PEFTアダプタ形式 (Unsloth非依存)</b><br/>unsloth / hf どちらで学習しても標準PEFT形式で出力<br/>Unslothなしの評価環境・本番推論基盤へそのまま移行可能"]
    end

    subgraph EvalFlow["5. 評価フェーズ: src/evaluate.py (/opt/venv-eval・Unsloth非依存)"]
        direction TB
        EvalMode{"<b>① 評価モード切替</b><br/>--adapter 引数の有無"}
        BaseLoad["<b>ベースライン評価 (make baseline)</b><br/>AutoModelForCausalLM のみ読込<br/>(4bit時はNF4 / double_quant / bf16)"]
        AdapterLoad["<b>学習後評価 (make eval)</b><br/>ベースモデル読込後<br/>PeftModel.from_pretrained でアダプタ適用"]
        EvalData["<b>評価データ (data/eval.jsonl)</b><br/>system / input / expected(正解category・priority)"]
        GenInfer["<b>② 決定的推論 (greedy decoding)</b><br/>apply_chat_template(add_generation_prompt=True)<br/>model.generate(max_new_tokens=128, do_sample=False)<br/>サンプルごとの推論レイテンシを計測"]
        Scoring["<b>③ 自動採点 (score_output) & 失敗ログ収集</b><br/>5指標を判定: valid_json / has_keys(必須3キー) /<br/>category_match / priority_match / exact_match<br/>不一致サンプルは failures に生出力ごと記録"]
        EvalReport["<b>④ 評価JSONレポート出力</b><br/>・ベースライン: outputs/eval_baseline.json<br/>・学習後: outputs/eval_{backend}.json<br/>(各正答率・平均レイテンシ・ピークVRAM・失敗一覧)"]

        EvalMode -->|"なし"| BaseLoad
        EvalMode -->|"あり"| AdapterLoad
        BaseLoad --> GenInfer
        AdapterLoad --> GenInfer
        EvalData --> GenInfer
        GenInfer --> Scoring
        Scoring --> EvalReport
    end

    subgraph Delivery["6. 再現性・納品対応 (Makefile)"]
        direction TB
        LockOut["<b>make lock (納品用ロックファイル生成)</b><br/>uv pip freeze で両仮想環境の依存パッケージを完全固定<br/>docker/requirements-train.lock & requirements-eval.lock"]
    end

    Title --> VenvCheck
    TrainVenv --> YamlCfg
    EvalVenv --> YamlCfg
    YamlCfg --> ImportOrder
    SaveArtifacts --> PeftAdapter
    PeftAdapter --> EvalMode
    EvalReport --> LockOut

    classDef titleBox fill:#1e293b,stroke:#0f172a,color:#ffffff,stroke-width:2px
    classDef guardNode fill:#f3e8ff,stroke:#7c3aed,color:#4c1d95,stroke-width:1.5px
    classDef cfgNode fill:#f8fafc,stroke:#64748b,color:#1e293b,stroke-width:1.5px
    classDef trainNode fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef bridgeNode fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef evalNode fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:1.5px

    class Title titleBox
    class VenvCheck guardNode
    class YamlCfg,TrainData,EvalData,LockOut cfgNode
    class TrainVenv,ImportOrder,BackendBranch,UnslothPath,HfPath,PadFix,SFTTrain,SaveArtifacts trainNode
    class PeftAdapter bridgeNode
    class EvalVenv,EvalMode,BaseLoad,AdapterLoad,GenInfer,Scoring,EvalReport evalNode
```

# slm-poc-template：仮想環境分離とリーク防止を備えた Optuna HPO・評価パイプライン全体像 @2026/12/13 17:02 #reviewed

`slm-poc-template`（SLM：小規模言語モデルの LoRA / QLoRA ファインチューニング検証用テンプレート）における、Optuna と `optuna-dashboard` を統合したハイパーパラメータ最適化（HPO）および最終評価パイプラインの全体アーキテクチャを示す図です。

本構成は、学習・評価・HPO の各責務を **3つの独立した Python 仮想環境（venv）とサブプロセス実行で厳格に分離** し、学習・評価パイプラインへの Optuna 混入および評価環境への Unsloth 依存を構造的に排除している点が特徴です。さらに、データセットを学習用（`train.jsonl`）・HPO 評価用（`dev.jsonl`）・最終評価用（`eval.jsonl`）の 3 系統に分離して起動前にリークを検証し、試行ごとの障害隔離（OOM やタイムアウト発生時の継続実行）、上位 K 件以外のアダプタ自動削除による容量制御、PostgreSQL と `optuna-dashboard` による可視化、最良設定の標準 YAML への昇格（Promote）から再現ビルド用ロックファイル出力までを一貫して扱います。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000, "useMaxWidth": true}, "themeVariables": {"fontSize": "26px"}}}%%
flowchart TB
    %% 視認性確保のためのスタイル定義（明暗テーマ両対応の配色）
    classDef inputBox fill:#EEF6FF,stroke:#3B82F6,stroke-width:1.5px,color:#111827
    classDef hpoBox fill:#F3E8FF,stroke:#7C3AED,stroke-width:1.5px,color:#111827
    classDef trainBox fill:#ECFDF5,stroke:#059669,stroke-width:1.5px,color:#111827
    classDef evalBox fill:#FFF7ED,stroke:#EA580C,stroke-width:1.5px,color:#111827
    classDef storeBox fill:#F1F5F9,stroke:#475569,stroke-width:1.5px,color:#111827
    classDef finalBox fill:#FEFCE8,stroke:#CA8A04,stroke-width:1.5px,color:#111827
    classDef warnBox fill:#FEF2F2,stroke:#DC2626,stroke-width:1.5px,color:#111827

    %% 1. 入力設定とデータ分離境界
    subgraph S1["1. 設定入力とデータ3分割（リーク防止の前提）"]
        direction TB
        CFG["設定 YAML 入力<br/>・ベース設定: sample_json_extraction.yaml<br/>・HPO定義: hpo_sample.yaml<br/>（探索4軸・lora.alpha連動・目的関数重み）"]:::inputBox
        DATA["データセット3分割（相互非重複）<br/>・data/train.jsonl（SFT 学習用）<br/>・data/dev.jsonl（HPO 試行評価専用）<br/>・data/eval.jsonl（昇格後の最終評価専用）"]:::inputBox
        GUARD["起動前契約検証（src/hpo/config.py）<br/>dev_path が train_path / eval_path と<br/>同一ファイルなら即エラー停止（リーク遮断）"]:::warnBox

        CFG --> GUARD
        DATA --> GUARD
    end

    %% 2. HPO オーケストレータ層
    subgraph S2["2. HPO 制御層（/opt/venv-hpo：MLライブラリ非混入）"]
        direction TB
        CLI["エントリポイント: make hpo<br/>src/hpo/cli.py → runner.py<br/>（AST検証で torch/unsloth 等の直接import禁止）"]:::hpoBox
        TPE["探索制御（Optuna Study）<br/>・Trial 0 にベースライン設定を自動投入<br/>・TPEサンプラー（多変量・constant_liar）で4軸提案<br/>  learning_rate / lora.r / grad_accum / max_steps<br/>・NopPruner（途中打ち切りなし）"]:::hpoBox
        EXEC["試行エグゼキュータ抽象化（src/hpo/executor.py）<br/>・通常実行: SubprocessTrialExecutor（隔離実行）<br/>・検証実行: DryRunTrialExecutor（--dry-run・GPU不要）"]:::hpoBox

        CLI --> TPE --> EXEC
    end

    GUARD -->|検証通過| CLI

    %% 3. サブプロセス隔離実行層
    subgraph S3["3. 試行ごとのサブプロセス隔離実行（train コンテナ内）"]
        direction TB
        SUB_TRAIN["学習サブプロセス（/opt/venv-train：Optuna非混入）<br/>src/train.py + model_loader.py + hf_utils.py<br/>・バックエンド切替: unsloth（高速） / hf（標準）<br/>・出力: 標準PEFTアダプタ, train_meta.json, train.log"]:::trainBox
        SUB_EVAL["評価サブプロセス（/opt/venv-eval：Unsloth/Optuna非混入）<br/>src/evaluate.py + scoring.py（dev.jsonl で推論評価）<br/>・厳格 JSON 5指標採点（valid_json / schema / category / priority / exact）<br/>・出力: eval.json, eval.log（標準PEFT互換性を同時検証）"]:::evalBox
        FAULT["障害分類・継続制御（タイムアウト監視付き）<br/>OOM / TIMEOUT / TRAIN_ERROR / EVAL_ERROR に分類<br/>→ error.log 記録・重い中間物を削除し次試行へ継続"]:::warnBox

        SUB_TRAIN -->|学習済みアダプタを引渡し| SUB_EVAL
        SUB_TRAIN -. 異常終了・タイムアウト .-> FAULT
        SUB_EVAL -. 異常終了・タイムアウト .-> FAULT
    end

    EXEC -->|1試行ごとに別プロセス起動| SUB_TRAIN

    %% 4. 永続化・可視化・バックアップ層
    subgraph S4["4. 永続化・容量管理・可視化基盤（Docker Compose 連携）"]
        direction TB
        SCORE["目的関数スコア算出（runner.py）<br/>5指標の重み付きスコアを計算し<br/>固定設定属性・指標・失敗件数を記録"]:::hpoBox
        PG["PostgreSQL（postgres:16-alpine・外部ポート非公開）<br/>・optuna-db-init が初回スキーマを初期化<br/>・Study / 全試行スコア / 属性を永続化（optuna_postgres_data）"]:::storeBox
        ART["Artifact 登録 & 容量整理（src/hpo/storage.py）<br/>・軽量テキストのみ /opt/optuna/artifacts へ登録<br/>  （trial_config.yaml, eval.json, failures.jsonl, error.log）<br/>・adapter 等は完了上位 keep_top_k_adapters 件のみ保持"]:::storeBox
        DASH["optuna-dashboard（127.0.0.1:8080 常駐）<br/>試行推移・パラメータ重要度・failures.jsonl を<br/>ブラウザ上でリアルタイム可視化"]:::storeBox
        BACKUP["DB バックアップ出力: make hpo-export<br/>src/hpo/export.py（PostgreSQL は pg_dump / SQLite は<br/>オンラインバックアップでアトミック書出）"]:::storeBox

        SCORE --> PG
        SCORE --> ART
        PG --> DASH
        ART --> DASH
        PG -. 任意タイミングで退避 .-> BACKUP
    end

    SUB_EVAL -->|eval.json + train_meta.json 返却| SCORE
    FAULT -. FAIL状態とエラー種別を記録 .-> PG
    FAULT -. "error.log を登録" .-> ART
    SCORE -. 予算内で次試行を反復 .-> TPE

    %% 5. 昇格・最終評価・納品層
    subgraph S5["5. 最良設定の昇格と Optuna 非依存の最終評価・品質保証"]
        direction TB
        PROMOTE["最良設定の昇格: make hpo-promote<br/>最良または指定試行を標準 YAML（best_from_hpo.yaml）へ書出<br/>（Optuna専用キー非混入・data.eval_path を維持）"]:::finalBox
        FINAL["最終評価パイプライン: make all（Optuna完全非依存）<br/>baseline → train（venv-train）→ eval（venv-eval / evalコンテナ）<br/>※ここで初めて最終評価用 data/eval.jsonl を使用"]:::finalBox
        DELIVER["再現納品 & 品質検査<br/>・make lock: 学習/評価の依存ロック（.lock）書出（再現ビルド対応）<br/>・make qa: .venv 上で Ruff / Mypy(strict) / Pytest を一括実行"]:::finalBox

        PROMOTE --> FINAL --> DELIVER
    end

    PG -->|最良・指定試行のパラメータ取得| PROMOTE
    DATA -. "最終評価データ eval.jsonl を供給" .-> FINAL
```