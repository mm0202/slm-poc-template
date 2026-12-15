from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from src.config_io import (
    load_yaml,
    resolve_adapter_dir,
    resolve_backend,
    resolve_train_output_dir,
    save_yaml,
)
from src.hf_utils import (
    build_4bit_quant_config,
    ensure_pad_token,
    get_peak_vram_gb,
    reset_peak_vram,
    resolve_compute_dtype,
    resolve_training_precision,
)
from src.train import resolve_warmup_kwargs


class _DummySftWithRatio:
    def __init__(self, warmup_steps: int | float = 0, warmup_ratio: float = 0.0) -> None:
        del warmup_steps, warmup_ratio


class _DummySftWithoutRatio:
    def __init__(self, warmup_steps: int | float = 0) -> None:
        del warmup_steps


class TestTrainWarmup(unittest.TestCase):
    def test_resolve_warmup_kwargs_variants(self) -> None:
        self.assertEqual(
            resolve_warmup_kwargs({"warmup_steps": 5}, _DummySftWithRatio),
            {"warmup_steps": 5},
        )
        self.assertEqual(
            resolve_warmup_kwargs({"warmup_steps": 5, "warmup_ratio": 0.1}, _DummySftWithRatio),
            {"warmup_steps": 0, "warmup_ratio": 0.1},
        )
        self.assertEqual(
            resolve_warmup_kwargs({"warmup_steps": 5, "warmup_ratio": 0.1}, _DummySftWithoutRatio),
            {"warmup_steps": 0.1},
        )
        for bad_ratio in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                resolve_warmup_kwargs(
                    {"warmup_steps": 5, "warmup_ratio": bad_ratio}, _DummySftWithRatio
                )


class TestConfigIo(unittest.TestCase):
    def test_load_and_save_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            yaml_path = tmp / "sub/cfg.yaml"
            save_yaml(yaml_path, {"backend": "unsloth"}, header_comment="# header")
            text = yaml_path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# header\n"))
            self.assertEqual(load_yaml(yaml_path), {"backend": "unsloth"})

            bad_path = tmp / "list.yaml"
            bad_path.write_text("- item1\n- item2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_yaml(bad_path)

    def test_resolve_backend_and_paths(self) -> None:
        cfg: dict[str, Any] = {
            "backend": "unsloth",
            "training": {"output_dir": "outputs/demo"},
        }
        self.assertEqual(resolve_backend(cfg), "unsloth")
        self.assertEqual(resolve_backend(cfg, "hf"), "hf")
        self.assertEqual(resolve_train_output_dir(cfg), Path("outputs/demo/unsloth"))
        self.assertEqual(
            resolve_train_output_dir(cfg, backend="hf"),
            Path("outputs/demo/hf"),
        )
        self.assertEqual(
            resolve_train_output_dir(cfg, output_dir_override="outputs/custom"),
            Path("outputs/custom"),
        )
        self.assertEqual(
            resolve_adapter_dir(cfg, backend="hf"),
            Path("outputs/demo/hf/adapter"),
        )
        with self.assertRaises(ValueError):
            resolve_backend(cfg, "invalid")


class TestHfUtils(unittest.TestCase):
    def _make_fake_torch(self, *, cuda_available: bool, bf16_supported: bool) -> Any:
        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"  # type: ignore[attr-defined]
        fake_torch.float16 = "float16"  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        cuda = types.SimpleNamespace(
            is_available=lambda: cuda_available,
            is_bf16_supported=lambda: bf16_supported,
            reset_peak_memory_stats=MagicMock(),
            max_memory_allocated=lambda: 2 * (1024**3),
        )
        fake_torch.cuda = cuda  # type: ignore[attr-defined]
        return fake_torch

    def test_precision_and_vram_by_device_capability(self) -> None:
        # CPU 環境
        cpu_torch = self._make_fake_torch(cuda_available=False, bf16_supported=False)
        with patch.dict(sys.modules, {"torch": cpu_torch}):
            self.assertEqual(resolve_compute_dtype(), "float32")
            self.assertEqual(resolve_training_precision(), (False, False))
            reset_peak_vram()
            cpu_torch.cuda.reset_peak_memory_stats.assert_not_called()
            self.assertEqual(get_peak_vram_gb(), 0.0)

        # CUDA あり・bf16 非対応 GPU
        fp16_torch = self._make_fake_torch(cuda_available=True, bf16_supported=False)
        with patch.dict(sys.modules, {"torch": fp16_torch}):
            self.assertEqual(resolve_compute_dtype(), "float16")
            self.assertEqual(resolve_training_precision(), (False, True))
            reset_peak_vram()
            fp16_torch.cuda.reset_peak_memory_stats.assert_called_once()
            self.assertEqual(get_peak_vram_gb(), 2.0)

        # CUDA あり・bf16 対応 GPU
        bf16_torch = self._make_fake_torch(cuda_available=True, bf16_supported=True)
        with patch.dict(sys.modules, {"torch": bf16_torch}):
            self.assertEqual(resolve_compute_dtype(), "bfloat16")
            self.assertEqual(resolve_training_precision(), (True, False))

    def test_quant_config_and_pad_token(self) -> None:
        fake_transformers = types.ModuleType("transformers")
        bnb_cls = MagicMock(side_effect=lambda **kw: kw)
        fake_transformers.BitsAndBytesConfig = bnb_cls  # type: ignore[attr-defined]
        bf16_torch = self._make_fake_torch(cuda_available=True, bf16_supported=True)

        with patch.dict(sys.modules, {"torch": bf16_torch, "transformers": fake_transformers}):
            self.assertIsNone(build_4bit_quant_config(False))
            qcfg = build_4bit_quant_config(True)
            self.assertEqual(
                qcfg,
                {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": True,
                    "bnb_4bit_compute_dtype": "bfloat16",
                },
            )

        tok_missing = types.SimpleNamespace(pad_token=None, eos_token="<eos>")
        self.assertEqual(ensure_pad_token(tok_missing).pad_token, "<eos>")

        tok_present = types.SimpleNamespace(pad_token="<pad>", eos_token="<eos>")
        self.assertEqual(ensure_pad_token(tok_present).pad_token, "<pad>")


if __name__ == "__main__":
    unittest.main()
