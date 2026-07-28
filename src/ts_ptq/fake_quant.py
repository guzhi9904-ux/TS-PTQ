from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class FakeQuantConfig:
    method: str
    label: str
    weight_bits: int
    activation_bits: int = 16
    group_size: int = 128
    symmetric: bool = True
    include_lm_head: bool = False
    awq_alpha: float = 0.5
    awq_scale_min: float = 0.25
    awq_scale_max: float = 4.0
    module_patterns: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "FakeQuantConfig":
        method = str(data.get("method", "fake_gptq"))
        return cls(
            method=method,
            label=str(data.get("label", method)),
            weight_bits=int(data.get("weight_bits", 4)),
            activation_bits=int(data.get("activation_bits", 16)),
            group_size=int(data.get("group_size", 128)),
            symmetric=bool(data.get("symmetric", True)),
            include_lm_head=bool(data.get("include_lm_head", False)),
            awq_alpha=float(data.get("awq_alpha", 0.5)),
            awq_scale_min=float(data.get("awq_scale_min", 0.25)),
            awq_scale_max=float(data.get("awq_scale_max", 4.0)),
            module_patterns=tuple(data.get("module_patterns", ()) or ()),
        )


def _reshape_groups(tensor: torch.Tensor, group_size: int, axis: int) -> tuple[torch.Tensor, tuple[int, ...], int]:
    moved = tensor.movedim(axis, -1)
    original_shape = tuple(moved.shape)
    width = original_shape[-1]
    size = width if group_size == -1 or group_size >= width else group_size
    if size <= 0:
        raise ValueError("group_size must be positive or -1")
    padding = (-width) % size
    if padding:
        moved = torch.nn.functional.pad(moved, (0, padding))
    grouped = moved.reshape(*moved.shape[:-1], -1, size)
    return grouped, original_shape, width


def fake_quantize_tensor(
    tensor: torch.Tensor,
    bits: int,
    *,
    group_size: int = 128,
    axis: int = -1,
    symmetric: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    if bits >= 16 or not tensor.is_floating_point():
        return tensor
    if bits < 2 or bits > 8:
        raise ValueError(f"fake quant supports 2..8 bits, got {bits}")

    grouped, original_shape, width = _reshape_groups(tensor, group_size, axis)
    compute = grouped.float()

    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        scale = (compute.abs().amax(dim=-1, keepdim=True) / max(qmax, 1)).clamp_min(eps)
        quantized = torch.round(compute / scale).clamp(qmin, qmax)
        dequantized = quantized * scale
    else:
        qmin = 0
        qmax = (1 << bits) - 1
        minimum = compute.amin(dim=-1, keepdim=True)
        maximum = compute.amax(dim=-1, keepdim=True)
        dynamic_range = maximum - minimum
        scale = (dynamic_range / max(qmax - qmin, 1)).clamp_min(eps)
        zero = torch.round(qmin - minimum / scale).clamp(qmin, qmax)
        quantized = torch.round(compute / scale + zero).clamp(qmin, qmax)
        dequantized = (quantized - zero) * scale
        dequantized = torch.where(dynamic_range <= eps, compute, dequantized)

    flattened = dequantized.reshape(*grouped.shape[:-2], -1)[..., :width]
    return flattened.reshape(original_shape).movedim(-1, axis).to(tensor.dtype)


def quantization_error(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.detach().float().reshape(-1)
    delta = candidate.detach().float().reshape(-1) - ref
    denom = ref.norm().clamp_min(1e-12)
    return {
        "mse": float(delta.square().mean().cpu().item()),
        "max_abs": float(delta.abs().max().cpu().item()),
        "relative_l2": float((delta.norm() / denom).cpu().item()),
    }


def iter_target_linears(
    model: torch.nn.Module,
    *,
    include_lm_head: bool = False,
    module_patterns: Iterable[str] = (),
) -> Iterable[tuple[str, torch.nn.Linear]]:
    compiled = [re.compile(pattern) for pattern in module_patterns]
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if not include_lm_head and name.endswith("lm_head"):
            continue
        if compiled and not any(pattern.search(name) for pattern in compiled):
            continue
        yield name, module


def _activation_mean_hook(
    name: str,
    sums: dict[str, torch.Tensor],
    counts: dict[str, int],
):
    def hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        if not args:
            return
        activations = args[0]
        if not isinstance(activations, torch.Tensor) or activations.numel() == 0:
            return
        flat = activations.detach().reshape(-1, activations.shape[-1]).float()
        current_sum = flat.abs().sum(dim=0).cpu()
        if name in sums:
            sums[name] += current_sum
            counts[name] += flat.shape[0]
        else:
            sums[name] = current_sum
            counts[name] = flat.shape[0]

    return hook


@torch.inference_mode()
def collect_activation_means(
    model: torch.nn.Module,
    input_batches: Iterable[torch.Tensor],
    quant_config: FakeQuantConfig,
) -> dict[str, torch.Tensor]:
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []
    device = next(model.parameters()).device
    try:
        for name, module in iter_target_linears(
            model,
            include_lm_head=quant_config.include_lm_head,
            module_patterns=quant_config.module_patterns,
        ):
            hooks.append(module.register_forward_pre_hook(_activation_mean_hook(name, sums, counts)))
        for batch in input_batches:
            model(input_ids=batch.to(device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()

    return {
        name: sums[name] / max(counts[name], 1)
        for name in sums
    }


def _awq_input_scale(weight: torch.Tensor, activation_mean: torch.Tensor, quant_config: FakeQuantConfig) -> torch.Tensor:
    act = activation_mean.to(device=weight.device, dtype=torch.float32).clamp_min(1e-8)
    normalized = act / act.mean().clamp_min(1e-8)
    scale = normalized.pow(quant_config.awq_alpha)
    scale = scale.clamp(quant_config.awq_scale_min, quant_config.awq_scale_max)
    geometric = math.sqrt(float(scale.max().item() * scale.min().item()))
    if geometric > 0:
        scale = scale / geometric
    return scale.to(dtype=weight.dtype)


@torch.inference_mode()
def apply_fake_quantization(
    model: torch.nn.Module,
    quant_config: FakeQuantConfig,
    *,
    calibration_batches: Iterable[torch.Tensor] | None = None,
) -> dict[str, Any]:
    method = quant_config.method.lower()
    if method not in {"fake_gptq", "fake_awq", "fake_rtn"}:
        raise ValueError(f"unsupported fake quant method: {quant_config.method}")

    activation_means: dict[str, torch.Tensor] = {}
    if method == "fake_awq":
        if calibration_batches is None:
            raise ValueError("fake_awq requires calibration batches")
        activation_means = collect_activation_means(model, calibration_batches, quant_config)

    layer_stats: list[dict[str, Any]] = []
    for name, module in iter_target_linears(
        model,
        include_lm_head=quant_config.include_lm_head,
        module_patterns=quant_config.module_patterns,
    ):
        reference = module.weight.detach().clone()
        if method == "fake_awq" and name in activation_means:
            scale = _awq_input_scale(reference, activation_means[name], quant_config)
            scaled = reference * scale.view(1, -1)
            quantized = fake_quantize_tensor(
                scaled,
                quant_config.weight_bits,
                group_size=quant_config.group_size,
                axis=1,
                symmetric=quant_config.symmetric,
            )
            quantized = quantized / scale.view(1, -1)
            scale_summary = {
                "awq_scale_min": float(scale.float().min().cpu().item()),
                "awq_scale_max": float(scale.float().max().cpu().item()),
                "awq_scale_mean": float(scale.float().mean().cpu().item()),
            }
        else:
            quantized = fake_quantize_tensor(
                reference,
                quant_config.weight_bits,
                group_size=quant_config.group_size,
                axis=1,
                symmetric=quant_config.symmetric,
            )
            scale_summary = {}

        module.weight.copy_(quantized)
        layer_stats.append(
            {
                "name": name,
                "shape": list(reference.shape),
                "weight_bits": quant_config.weight_bits,
                "group_size": quant_config.group_size,
                **quantization_error(reference, quantized),
                **scale_summary,
            }
        )

    rel_l2_values = [item["relative_l2"] for item in layer_stats]
    return {
        "method": quant_config.method,
        "label": quant_config.label,
        "weight_bits": quant_config.weight_bits,
        "activation_bits": quant_config.activation_bits,
        "group_size": quant_config.group_size,
        "num_quantized_linears": len(layer_stats),
        "mean_weight_relative_l2": float(sum(rel_l2_values) / max(len(rel_l2_values), 1)),
        "max_weight_relative_l2": float(max(rel_l2_values) if rel_l2_values else 0.0),
        "layers": layer_stats,
    }

