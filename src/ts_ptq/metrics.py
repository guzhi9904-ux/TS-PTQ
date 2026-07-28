from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def first_divergence(left: Sequence[int], right: Sequence[int]) -> int | None:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if int(left_token) != int(right_token):
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def top1_margin(logits: torch.Tensor) -> torch.Tensor:
    top2 = torch.topk(logits.float(), k=2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def token_nll(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)


def kl_js(fp_logits: torch.Tensor, quant_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp_log_probs = F.log_softmax(fp_logits.float(), dim=-1)
    quant_log_probs = F.log_softmax(quant_logits.float(), dim=-1)
    fp_probs = fp_log_probs.exp()
    quant_probs = quant_log_probs.exp()
    kl = (fp_probs * (fp_log_probs - quant_log_probs)).sum(dim=-1)
    mixture = 0.5 * (fp_probs + quant_probs)
    mixture_log = torch.log(mixture.clamp_min(1e-12))
    js = 0.5 * (fp_probs * (fp_log_probs - mixture_log)).sum(dim=-1)
    js = js + 0.5 * (quant_probs * (quant_log_probs - mixture_log)).sum(dim=-1)
    return kl, js


def hidden_cosine_l2(fp_hidden: torch.Tensor, quant_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp = fp_hidden.float()
    quant = quant_hidden.float()
    cosine = F.cosine_similarity(fp, quant, dim=-1)
    denom = fp.norm(dim=-1).clamp_min(1e-12)
    rel_l2 = (quant - fp).norm(dim=-1) / denom
    return cosine, rel_l2


def safe_float(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().cpu().item())
    return float(value)

