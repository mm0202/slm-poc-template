from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REQUIRED_KEYS = {"category", "priority", "summary"}


def load_eval_model(model_name: str, adapter_path: str | None, load_in_4bit: bool):
    quant_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if load_in_4bit
        else None
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def score_output(raw_text: str, expected: dict) -> dict:
    try:
        parsed = json.loads(raw_text.strip())
        valid_json = isinstance(parsed, dict)
    except json.JSONDecodeError:
        parsed = None
        valid_json = False

    has_keys = valid_json and REQUIRED_KEYS.issubset(parsed.keys())
    cat_match = has_keys and parsed.get("category") == expected["category"]
    prio_match = has_keys and parsed.get("priority") == expected["priority"]
    return {
        "valid_json": valid_json,
        "has_keys": has_keys,
        "category_match": cat_match,
        "priority_match": prio_match,
        "exact_match": cat_match and prio_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", default=None, help="PEFT adapter dir (omit for baseline)")
    parser.add_argument(
        "--eval-path",
        default=None,
        help="Override evaluation JSONL path (defaults to data.eval_path in config)",
    )
    parser.add_argument("--report", required=True, help="Output JSON report path")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_path = Path(args.eval_path) if args.eval_path else Path(cfg["data"]["eval_path"])
    eval_rows = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not eval_rows:
        raise ValueError(f"Evaluation file is empty: {eval_path}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer = load_eval_model(
        cfg["model"]["name"], args.adapter, cfg["model"]["load_in_4bit"]
    )

    results = []
    failures = []
    latencies = []

    for idx, row in enumerate(eval_rows):
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["input"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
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

    n = len(results)
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "model": cfg["model"]["name"],
        "adapter": args.adapter or "baseline(none)",
        "eval_path": str(eval_path),
        "samples": n,
        "valid_json_rate": round(sum(r["valid_json"] for r in results) / n, 3),
        "schema_ok_rate": round(sum(r["has_keys"] for r in results) / n, 3),
        "category_acc": round(sum(r["category_match"] for r in results) / n, 3),
        "priority_acc": round(sum(r["priority_match"] for r in results) / n, 3),
        "exact_match_rate": round(sum(r["exact_match"] for r in results) / n, 3),
        "avg_latency_sec": round(sum(latencies) / n, 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "failures": failures,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()