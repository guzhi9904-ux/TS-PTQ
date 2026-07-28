from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class ModelBundle:
    model: Any
    tokenizer: Any
    model_id: str

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device


def _dtype_from_name(name: str | None) -> torch.dtype | None:
    if not name:
        return None
    if not hasattr(torch, name):
        raise ValueError(f"unknown torch dtype: {name}")
    value = getattr(torch, name)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"not a torch dtype: {name}")
    return value


def load_model_bundle(config: dict[str, Any]) -> ModelBundle:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = str(config["model_id"])
    trust_remote_code = bool(config.get("trust_remote_code", False))
    revision = config.get("revision")
    device_map = config.get("device_map", "auto")
    dtype = _dtype_from_name(config.get("dtype", "bfloat16"))

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "revision": revision,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if dtype is not None:
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return ModelBundle(model=model, tokenizer=tokenizer, model_id=model_id)


def encode_prompt(
    tokenizer: Any,
    question: str,
    *,
    system_prompt: str | None = None,
    enable_thinking: bool | None = None,
) -> torch.Tensor:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})

    if hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        return encoded

    prompt = question if not system_prompt else f"{system_prompt}\n\n{question}"
    encoded = tokenizer(prompt, return_tensors="pt")
    return encoded["input_ids"]

