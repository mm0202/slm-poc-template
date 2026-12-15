from __future__ import annotations

from typing import Any


def resolve_compute_dtype() -> Any:
    """実行環境（CUDA / bf16 対応状況）に応じた計算用 torch.dtype を返す。"""
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def resolve_training_precision() -> tuple[bool, bool]:
    """学習設定（bf16, fp16）のブール値ペアを返す。CPU 環境では (False, False)。"""
    import torch

    if not torch.cuda.is_available():
        return False, False
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    return use_bf16, not use_bf16


def build_4bit_quant_config(
    load_in_4bit: bool,
    compute_dtype: Any | None = None,
) -> Any | None:
    """4bit 量子化が有効な場合に NF4 BitsAndBytesConfig を生成する。"""
    if not load_in_4bit:
        return None
    from transformers import BitsAndBytesConfig

    resolved_dtype = compute_dtype if compute_dtype is not None else resolve_compute_dtype()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=resolved_dtype,
    )


def ensure_pad_token(tokenizer: Any) -> Any:
    """tokenizer.pad_token が未設定の場合に eos_token を補完して返す。"""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def reset_peak_vram() -> None:
    """CUDA 利用時のみピーク VRAM 計測カウンタをリセットする。"""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_gb() -> float:
    """CUDA 利用時のピーク割り当て VRAM（GB）を返す。非利用時は 0.0。"""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024**3))
