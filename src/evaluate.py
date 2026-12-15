from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config_io import load_yaml, resolve_adapter_dir, resolve_backend
from src.scoring import (
    REQUIRED_KEYS,
    build_eval_summary,
    load_eval_rows,
    score_output,
)

__all__ = [
    "REQUIRED_KEYS",
    "build_eval_summary",
    "build_parser",
    "load_eval_model",
    "load_eval_rows",
    "main",
    "resolve_eval_targets",
    "resolve_max_new_tokens",
    "score_output",
]


def load_eval_model(
    model_name: str,
    adapter_path: str | None,
    load_in_4bit: bool,
) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.hf_utils import (
        build_4bit_quant_config,
        ensure_pad_token,
        resolve_compute_dtype,
    )

    compute_dtype = resolve_compute_dtype()
    quant_config = build_4bit_quant_config(load_in_4bit, compute_dtype=compute_dtype)
    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(adapter_path or model_name))
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        dtype=compute_dtype,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--adapter",
        default=None,
        help="PEFT アダプタのディレクトリ（省略時はベースライン評価）",
    )
    parser.add_argument(
        "--backend",
        choices=["unsloth", "hf"],
        default=None,
        help="設定 YAML の backend を上書き（--use-trained-adapter 使用時）",
    )
    parser.add_argument(
        "--use-trained-adapter",
        action="store_true",
        help="設定 YAML の training.output_dir と実効バックエンドからアダプタパスを自動解決",
    )
    parser.add_argument(
        "--eval-path",
        default=None,
        help="評価用 JSONL のパスを上書き（既定: 設定ファイルの data.eval_path）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="生成する最大新規トークン数（既定: evaluation.max_new_tokens または 128）",
    )
    parser.add_argument(
        "--report",
        default=None,
        help=(
            "出力する JSON レポートのパス"
            "（既定: outputs/eval_baseline.json または outputs/eval_<backend>.json）"
        ),
    )
    return parser


def resolve_eval_targets(
    args: argparse.Namespace,
    cfg: dict[str, Any],
) -> tuple[str | None, Path, Path]:
    """CLI 引数と設定から (adapter_path, eval_path, report_path) を解決する。"""
    if args.adapter and args.use_trained_adapter:
        raise ValueError("--adapter と --use-trained-adapter は同時に指定できません")

    adapter_path: str | None = args.adapter
    if args.use_trained_adapter:
        effective_backend = resolve_backend(cfg, args.backend)
        adapter_path = str(resolve_adapter_dir(cfg, backend=effective_backend))
        default_report = Path("outputs") / f"eval_{effective_backend}.json"
    else:
        if args.backend is not None:
            resolve_backend(cfg, args.backend)
        default_report = Path("outputs/eval_baseline.json")

    eval_path = Path(args.eval_path) if args.eval_path else Path(cfg["data"]["eval_path"])
    report_path = Path(args.report) if args.report else default_report
    return adapter_path, eval_path, report_path


def resolve_max_new_tokens(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """CLI 引数または設定 YAML の evaluation.max_new_tokens から生成トークン上限を解決する。"""
    raw_val = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else (cfg.get("evaluation") or {}).get("max_new_tokens", 128)
    )
    max_new_tokens = int(raw_val)
    if max_new_tokens <= 0:
        raise ValueError(
            f"max_new_tokens は 1 以上で指定してください（指定値: {max_new_tokens}）"
        )
    return max_new_tokens


def _configure_greedy_generation(model: Any) -> None:
    """do_sample=False 実行時のサンプリング系フラグ警告を抑止する。"""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    gen_cfg.do_sample = False
    for attr in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "typical_p",
        "epsilon_cutoff",
        "eta_cutoff",
    ):
        if hasattr(gen_cfg, attr):
            setattr(gen_cfg, attr, None)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.adapter and args.use_trained_adapter:
        parser.error("--adapter と --use-trained-adapter は同時に指定できません")

    cfg = load_yaml(args.config)
    adapter_path, eval_path, report_path = resolve_eval_targets(args, cfg)
    max_new_tokens = resolve_max_new_tokens(args, cfg)
    eval_rows = load_eval_rows(eval_path)

    import torch

    from src.hf_utils import get_peak_vram_gb, reset_peak_vram

    reset_peak_vram()

    model, tokenizer = load_eval_model(
        cfg["model"]["name"], adapter_path, bool(cfg["model"]["load_in_4bit"])
    )
    _configure_greedy_generation(model)

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    results: list[dict[str, bool]] = []
    failures: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, row in enumerate(eval_rows):
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["input"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(model.device)

        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
        latencies.append(time.perf_counter() - start)

        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        score = score_output(raw_text, row["expected"])
        results.append(score)

        if not score["exact_match"]:
            failures.append(
                {
                    "id": idx,
                    "input": row["input"],
                    "expected": row["expected"],
                    "raw_output": raw_text,
                    "score": score,
                }
            )

    summary = build_eval_summary(
        model_name=str(cfg["model"]["name"]),
        adapter_label=adapter_path or "baseline(none)",
        eval_path=eval_path,
        results=results,
        latencies=latencies,
        peak_vram_gb=get_peak_vram_gb(),
        failures=failures,
        experiment_name=cfg.get("experiment_name"),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
