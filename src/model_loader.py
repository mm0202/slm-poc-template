from __future__ import annotations

from typing import Any


def load_model_and_tokenizer(cfg: dict[str, Any]) -> tuple[Any, Any]:
    backend = cfg["backend"]
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    seed = cfg["training"]["seed"]

    if backend == "unsloth":
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_cfg["name"],
            max_seq_length=model_cfg["max_seq_length"],
            load_in_4bit=model_cfg["load_in_4bit"],
            dtype=None,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )

    elif backend == "hf":
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        quant_config = None
        if model_cfg["load_in_4bit"]:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["name"],
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if model_cfg["load_in_4bit"]:
            model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    else:
        raise ValueError(f"Unsupported backend: {backend}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer