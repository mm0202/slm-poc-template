from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml

from src.evaluate import build_parser, main, resolve_eval_targets, resolve_max_new_tokens
from src.scoring import REQUIRED_KEYS, build_eval_summary, load_eval_rows, score_output


class _FakeTensor(list[int]):
    @property
    def shape(self) -> tuple[int, int]:
        return (1, 3)


class _FakeBatch(dict[str, Any]):
    def to(self, _device: Any) -> _FakeBatch:
        return self


class TestScoring(unittest.TestCase):
    def test_score_output_exact_match(self) -> None:
        raw = '{"category": "billing", "priority": "high", "summary": "二重課金"}'
        res = score_output(raw, {"category": "billing", "priority": "high"})
        self.assertEqual(
            res,
            {
                "valid_json": True,
                "has_keys": True,
                "category_match": True,
                "priority_match": True,
                "exact_match": True,
            },
        )

    def test_score_output_partial_and_invalid_cases(self) -> None:
        # カテゴリ一致・優先度不一致
        mismatch = score_output(
            '  {"category": "bug", "priority": "low", "summary": "エラー"}  ',
            {"category": "bug", "priority": "high"},
        )
        self.assertTrue(mismatch["valid_json"])
        self.assertTrue(mismatch["has_keys"])
        self.assertTrue(mismatch["category_match"])
        self.assertFalse(mismatch["priority_match"])
        self.assertFalse(mismatch["exact_match"])

        # 必須キー欠落 (summary がない)
        missing_key = score_output(
            '{"category": "bug", "priority": "high"}',
            {"category": "bug", "priority": "high"},
        )
        self.assertTrue(missing_key["valid_json"])
        self.assertFalse(missing_key["has_keys"])
        self.assertFalse(missing_key["exact_match"])

        # JSON だが辞書ではない
        non_dict = score_output('["bug", "high"]', {"category": "bug", "priority": "high"})
        self.assertFalse(non_dict["valid_json"])
        self.assertFalse(non_dict["has_keys"])

        # Markdown コードフェンス付き（厳格採点では不正 JSON）
        fenced = score_output(
            '```json\n{"category": "bug", "priority": "high", "summary": "x"}\n```',
            {"category": "bug", "priority": "high"},
        )
        self.assertFalse(fenced["valid_json"])

        # 空文字列
        empty = score_output("   ", {"category": "bug", "priority": "high"})
        self.assertFalse(empty["valid_json"])
        self.assertEqual(REQUIRED_KEYS, {"category", "priority", "summary"})

    def test_load_eval_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            valid_path = tmp / "eval.jsonl"
            valid_path.write_text(
                json.dumps({"system": "s", "input": "i", "expected": {"category": "bug"}})
                + "\n\n",
                encoding="utf-8",
            )
            rows = load_eval_rows(valid_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["input"], "i")

            empty_path = tmp / "empty.jsonl"
            empty_path.write_text("\n  \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_eval_rows(empty_path)

    def test_build_eval_summary(self) -> None:
        results = [
            {
                "valid_json": True,
                "has_keys": True,
                "category_match": True,
                "priority_match": True,
                "exact_match": True,
            },
            {
                "valid_json": True,
                "has_keys": True,
                "category_match": True,
                "priority_match": False,
                "exact_match": False,
            },
            {
                "valid_json": False,
                "has_keys": False,
                "category_match": False,
                "priority_match": False,
                "exact_match": False,
            },
        ]
        summary = build_eval_summary(
            model_name="Qwen/Qwen2.5-3B-Instruct",
            adapter_label="baseline(none)",
            eval_path=Path("data/eval.jsonl"),
            results=results,
            latencies=[1.0, 2.0, 3.0],
            peak_vram_gb=1.234,
            failures=[{"id": 1}, {"id": 2}],
            experiment_name="exp1",
        )
        self.assertEqual(summary["experiment_name"], "exp1")
        self.assertEqual(summary["samples"], 3)
        self.assertEqual(summary["valid_json_rate"], 0.667)
        self.assertEqual(summary["schema_ok_rate"], 0.667)
        self.assertEqual(summary["category_acc"], 0.667)
        self.assertEqual(summary["priority_acc"], 0.333)
        self.assertEqual(summary["exact_match_rate"], 0.333)
        self.assertEqual(summary["avg_latency_sec"], 2.0)
        self.assertEqual(summary["peak_vram_gb"], 1.23)
        self.assertEqual(len(summary["failures"]), 2)


class TestEvaluateCliResolution(unittest.TestCase):
    def test_resolve_eval_targets_baseline_and_trained_adapter(self) -> None:
        cfg = {
            "backend": "unsloth",
            "data": {"eval_path": "data/eval.jsonl"},
            "training": {"output_dir": "outputs/exp"},
        }
        parser = build_parser()

        # ベースライン既定値
        args_base = parser.parse_args(["--config", "c.yaml"])
        adapter, eval_path, report = resolve_eval_targets(args_base, cfg)
        self.assertIsNone(adapter)
        self.assertEqual(eval_path, Path("data/eval.jsonl"))
        self.assertEqual(report, Path("outputs/eval_baseline.json"))

        # --use-trained-adapter と --backend hf 上書き
        args_hf = parser.parse_args(
            ["--config", "c.yaml", "--use-trained-adapter", "--backend", "hf"]
        )
        adapter_hf, _, report_hf = resolve_eval_targets(args_hf, cfg)
        self.assertEqual(adapter_hf, "outputs/exp/hf/adapter")
        self.assertEqual(report_hf, Path("outputs/eval_hf.json"))

        # --adapter と --use-trained-adapter の同時指定はエラー
        args_both = parser.parse_args(
            ["--config", "c.yaml", "--adapter", "a", "--use-trained-adapter"]
        )
        with self.assertRaises(ValueError):
            resolve_eval_targets(args_both, cfg)

    def test_resolve_max_new_tokens(self) -> None:
        parser = build_parser()
        args_default = parser.parse_args(["--config", "c.yaml"])
        self.assertEqual(resolve_max_new_tokens(args_default, {}), 128)
        self.assertEqual(
            resolve_max_new_tokens(args_default, {"evaluation": {"max_new_tokens": 256}}),
            256,
        )
        args_cli = parser.parse_args(["--config", "c.yaml", "--max-new-tokens", "64"])
        self.assertEqual(
            resolve_max_new_tokens(args_cli, {"evaluation": {"max_new_tokens": 256}}),
            64,
        )
        args_bad = parser.parse_args(["--config", "c.yaml", "--max-new-tokens", "0"])
        with self.assertRaises(ValueError):
            resolve_max_new_tokens(args_bad, {})

    def test_main_inference_portability_and_greedy_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            eval_path = tmp / "eval.jsonl"
            eval_path.write_text(
                json.dumps(
                    {
                        "system": "sys",
                        "input": "hello",
                        "expected": {"category": "billing", "priority": "high"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cfg_path = tmp / "cfg.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "experiment_name": "demo",
                        "backend": "unsloth",
                        "model": {"name": "dummy-model", "load_in_4bit": False},
                        "data": {"eval_path": str(eval_path)},
                        "evaluation": {"max_new_tokens": 64},
                    }
                ),
                encoding="utf-8",
            )
            report_path = tmp / "report.json"

            fake_gen_cfg = types.SimpleNamespace(
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.05,
            )
            fake_model = types.SimpleNamespace(
                device="cpu",
                generation_config=fake_gen_cfg,
                generate=MagicMock(return_value=[[1, 2, 3, 10, 11]]),
            )
            tok_calls: list[dict[str, Any]] = []

            class FakeTokenizer:
                pad_token_id = 99
                eos_token_id = 2

                def apply_chat_template(
                    self,
                    messages: list[dict[str, str]],
                    *,
                    tokenize: bool,
                    add_generation_prompt: bool,
                ) -> str:
                    del messages, tokenize, add_generation_prompt
                    return "<bos>prompt"

                def __call__(self, prompt: str, **kwargs: Any) -> _FakeBatch:
                    tok_calls.append({"prompt": prompt, **kwargs})
                    return _FakeBatch({"input_ids": _FakeTensor([1, 2, 3])})

                def decode(self, gen_ids: list[int], *, skip_special_tokens: bool) -> str:
                    del gen_ids, skip_special_tokens
                    return '{"category": "billing", "priority": "high", "summary": "ok"}'

            fake_tok = FakeTokenizer()
            inference_mode_mock = MagicMock(side_effect=lambda: contextlib.nullcontext())
            fake_torch = types.ModuleType("torch")
            fake_torch.inference_mode = inference_mode_mock  # type: ignore[attr-defined]
            fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: False
            )

            with (
                patch.dict(sys.modules, {"torch": fake_torch}),
                patch("src.evaluate.load_eval_model", return_value=(fake_model, fake_tok)),
            ):
                main(["--config", str(cfg_path), "--report", str(report_path)])

            self.assertEqual(len(tok_calls), 1)
            self.assertFalse(tok_calls[0]["add_special_tokens"])
            inference_mode_mock.assert_called_once()
            gen_kwargs = fake_model.generate.call_args.kwargs
            self.assertEqual(gen_kwargs["max_new_tokens"], 64)
            self.assertFalse(gen_kwargs["do_sample"])
            self.assertEqual(gen_kwargs["pad_token_id"], 99)

            self.assertFalse(fake_gen_cfg.do_sample)
            self.assertIsNone(fake_gen_cfg.temperature)
            self.assertIsNone(fake_gen_cfg.top_p)
            self.assertIsNone(fake_gen_cfg.top_k)
            self.assertIsNone(fake_gen_cfg.min_p)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["exact_match_rate"], 1.0)
            self.assertEqual(report["experiment_name"], "demo")


if __name__ == "__main__":
    unittest.main()
