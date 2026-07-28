from __future__ import annotations

from typing import Any


def add_token_risks(
    token_metrics: list[dict[str, Any]],
    *,
    quant_noise: float,
    margin_floor: float = 1e-4,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for item in token_metrics:
        fp_margin = max(float(item.get("fp_margin", 0.0)), margin_floor)
        hidden_rel_l2 = float(item.get("hidden_rel_l2_mean", 0.0))
        risk = float(quant_noise) * (1.0 / fp_margin) * (1.0 + hidden_rel_l2)
        enriched.append({**item, "bifurcation_risk": risk})
    return enriched


def summarize_risk(token_metrics: list[dict[str, Any]]) -> dict[str, float]:
    if not token_metrics:
        return {
            "risk_max": 0.0,
            "risk_mean": 0.0,
            "risk_at_first_tf_divergence": 0.0,
        }
    risks = [float(item.get("bifurcation_risk", 0.0)) for item in token_metrics]
    first_tf = next(
        (i for i, item in enumerate(token_metrics) if not bool(item.get("teacher_forced_top1_match", True))),
        None,
    )
    return {
        "risk_max": max(risks),
        "risk_mean": sum(risks) / len(risks),
        "risk_at_first_tf_divergence": risks[first_tf] if first_tf is not None else 0.0,
    }

