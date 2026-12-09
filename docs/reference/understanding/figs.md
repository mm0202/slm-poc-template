figs for understanding

# SLM（小規模言語モデル）PoCテンプレート全体像 @2026/12/10 07:23 #checked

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