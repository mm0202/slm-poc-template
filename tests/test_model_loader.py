from __future__ import annotations

import sys
import types
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from src.model_loader import load_model_and_tokenizer


def _base_cfg(backend: str, *, load_in_4bit: bool = True) -> dict[str, Any]:
    return {
        "backend": backend,
        "model": {
            "name": "Qwen/Qwen2.5-3B-Instruct",
            "max_seq_length": 1024,
            "load_in_4bit": load_in_4bit,
        },
        "lora": {
            "r": 16,
            "alpha": 16,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
        "training": {"seed": 42},
    }


class TestModelLoader(unittest.TestCase):
    def test_unsupported_backend_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            load_model_and_tokenizer(_base_cfg("unknown"))
        self.assertIn("Unsupported backend", str(ctx.exception))

    def test_pad_token_fallback_with_unsloth_backend(self) -> None:
        fake_tok = types.SimpleNamespace(pad_token=None, eos_token="<eos>")
        fake_model = object()
        fake_fast_lm = types.SimpleNamespace(
            from_pretrained=MagicMock(return_value=(fake_model, fake_tok)),
            get_peft_model=MagicMock(return_value=fake_model),
        )
        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastLanguageModel = fake_fast_lm  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"unsloth": fake_unsloth}):
            model, tok = load_model_and_tokenizer(_base_cfg("unsloth"))

        self.assertIs(model, fake_model)
        self.assertEqual(tok.pad_token, "<eos>")
        fake_fast_lm.from_pretrained.assert_called_once()
        fake_fast_lm.get_peft_model.assert_called_once()

    def test_hf_backend_uses_dtype_and_quant_config(self) -> None:
        fake_tok = types.SimpleNamespace(pad_token=None, eos_token="<eos>")
        fake_model = object()
        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "float16"  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        fake_torch.float32 = "float32"  # type: ignore[attr-defined]
        fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
        )

        auto_model_cls = types.SimpleNamespace(
            from_pretrained=MagicMock(return_value=fake_model)
        )
        auto_tok_cls = types.SimpleNamespace(from_pretrained=MagicMock(return_value=fake_tok))
        bnb_cls = MagicMock(side_effect=lambda **kw: {"bnb": kw})

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = auto_model_cls  # type: ignore[attr-defined]
        fake_transformers.AutoTokenizer = auto_tok_cls  # type: ignore[attr-defined]
        fake_transformers.BitsAndBytesConfig = bnb_cls  # type: ignore[attr-defined]

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = MagicMock(side_effect=lambda **kw: kw)  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = MagicMock(  # type: ignore[attr-defined]
            side_effect=lambda m: m
        )
        fake_peft.get_peft_model = MagicMock(  # type: ignore[attr-defined]
            side_effect=lambda m, _cfg: m
        )

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "peft": fake_peft,
            },
        ):
            model, tok = load_model_and_tokenizer(_base_cfg("hf", load_in_4bit=True))

        self.assertIs(model, fake_model)
        self.assertEqual(tok.pad_token, "<eos>")
        call_kwargs = auto_model_cls.from_pretrained.call_args.kwargs
        self.assertEqual(call_kwargs["dtype"], "bfloat16")
        self.assertNotIn("torch_dtype", call_kwargs)
        self.assertIsNotNone(call_kwargs["quantization_config"])
        fake_peft.prepare_model_for_kbit_training.assert_called_once()


if __name__ == "__main__":
    unittest.main()
