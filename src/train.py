from __future__ import annotations

import argparse
import inspect
import json
import time
from typing import Any

from src.config_io import load_yaml, resolve_backend, resolve_train_output_dir
from src.model_loader import load_model_and_tokenizer


def resolve_warmup_kwargs(train_cfg: dict[str, Any], sft_config_cls: type[Any]) -> dict[str, Any]:
    """transformers / trl のバージョン差異を吸収する。

    warmup 引数（warmup_ratio または float 型 warmup_steps）を解決して返す。
    """
    if train_cfg.get("warmup_ratio") is not None:
        ratio = float(train_cfg["warmup_ratio"])
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"training.warmup_ratio は 0.0 以上 1.0 未満で指定してください（指定値: {ratio}）"
            )
        params = inspect.signature(sft_config_cls).parameters
        if "warmup_ratio" in params:
            return {"warmup_steps": 0, "warmup_ratio": ratio}
        return {"warmup_steps": ratio}
    return {"warmup_steps": train_cfg["warmup_steps"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="設定 YAML ファイルのパス")
    parser.add_argument(
        "--backend",
        choices=["unsloth", "hf"],
        default=None,
        help="設定 YAML の backend を上書き（unsloth または hf）",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="出力先ディレクトリを上書き（既定: <training.output_dir>/<backend>）",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    effective_backend = resolve_backend(cfg, args.backend)
    cfg["backend"] = effective_backend

    # Unslothパッチ適用順序を守るため、先にモデルを読み込む
    model, tokenizer = load_model_and_tokenizer(cfg)

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    from src.hf_utils import get_peak_vram_gb, reset_peak_vram, resolve_training_precision

    dataset = load_dataset(
        "json", data_files=cfg["data"]["train_path"], split="train"
    )

    def format_chat(example: dict[str, Any]) -> dict[str, str]:
        text = str(
            tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        )
        return {"text": text}

    dataset = dataset.map(format_chat, remove_columns=dataset.column_names)

    train_cfg = cfg["training"]
    out_dir = resolve_train_output_dir(
        cfg,
        backend=effective_backend,
        output_dir_override=args.output_dir,
    )
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_bf16, use_fp16 = resolve_training_precision()
    sft_config = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=cfg["model"]["max_seq_length"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        max_steps=train_cfg["max_steps"],
        **resolve_warmup_kwargs(train_cfg, SFTConfig),
        logging_steps=train_cfg["logging_steps"],
        seed=train_cfg["seed"],
        bf16=use_bf16,
        fp16=use_fp16,
        optim="adamw_8bit",
        report_to="none",
        save_strategy="no",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_config,
    )

    reset_peak_vram()
    start = time.perf_counter()
    train_result = trainer.train()
    elapsed_sec = time.perf_counter() - start
    peak_vram_gb = get_peak_vram_gb()

    # 標準 PEFT アダプタ形式で保存（Unsloth非依存で読み込み可能）
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # 必要に応じて 16bit マージモデルを出力（Unsloth利用時）
    if train_cfg.get("export_merged_16bit") and effective_backend == "unsloth":
        merged_dir = out_dir / "merged_16bit"
        model.save_pretrained_merged(
            str(merged_dir), tokenizer, save_method="merged_16bit"
        )

    meta: dict[str, Any] = {
        "backend": effective_backend,
        "model": cfg["model"]["name"],
        "train_loss": train_result.training_loss,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "adapter_dir": str(adapter_dir),
    }
    if cfg.get("experiment_name") is not None:
        meta = {"experiment_name": cfg["experiment_name"], **meta}

    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
