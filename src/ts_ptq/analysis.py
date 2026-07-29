from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ts_ptq.io import ensure_parent, read_jsonl, write_json


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if converted == converted and converted not in {float("inf"), float("-inf")} else default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _max(values: list[float]) -> float:
    return max(values) if values else 0.0


def _min(values: list[float]) -> float:
    return min(values) if values else 0.0


def auroc(labels: list[bool], scores: list[float]) -> float | None:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    positives = sum(1 for label in labels if label)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None

    ranked = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ranked):
        end = index + 1
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        for _, label in ranked[index:end]:
            if label:
                rank_sum += average_rank
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def record_features(record: dict[str, Any]) -> dict[str, Any]:
    token_metrics = record.get("token_metrics", [])
    fp_margins = [_as_float(item.get("fp_margin", 0.0)) for item in token_metrics]
    risks = [_as_float(item.get("bifurcation_risk", 0.0)) for item in token_metrics]
    logit_js = [_as_float(item.get("logit_js", 0.0)) for item in token_metrics]
    hidden_l2 = [_as_float(item.get("hidden_rel_l2_mean", 0.0)) for item in token_metrics]
    target_nll_delta = [_as_float(item.get("target_nll_delta", 0.0)) for item in token_metrics]
    divergence = record.get("divergence", {})
    free_first = divergence.get("free_first_divergence")
    tf_first = divergence.get("teacher_forced_first_top1_divergence")

    return {
        "id": record.get("id"),
        "answer_flip": bool(divergence.get("answer_flip", False)),
        "fp_correct": record.get("fp16", {}).get("correct"),
        "quant_correct": record.get("quantized", {}).get("correct"),
        "free_first_divergence": "" if free_first is None else int(free_first),
        "teacher_forced_first_top1_divergence": "" if tf_first is None else int(tf_first),
        "output_tokens": int(record.get("fp16", {}).get("output_tokens", 0)),
        "risk_max": _max(risks),
        "risk_mean": _mean(risks),
        "min_fp_margin": _min(fp_margins),
        "inverse_min_fp_margin": 1.0 / max(_min(fp_margins), 1e-8) if fp_margins else 0.0,
        "max_logit_js": _max(logit_js),
        "mean_logit_js": _mean(logit_js),
        "max_hidden_rel_l2": _max(hidden_l2),
        "mean_hidden_rel_l2": _mean(hidden_l2),
        "max_target_nll_delta": _max(target_nll_delta),
        "mean_target_nll_delta": _mean(target_nll_delta),
    }


def summarize_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [record_features(record) for record in records]
    labels = [bool(row["answer_flip"]) for row in rows]
    feature_names = [
        "risk_max",
        "risk_mean",
        "inverse_min_fp_margin",
        "max_logit_js",
        "mean_logit_js",
        "max_hidden_rel_l2",
        "mean_hidden_rel_l2",
        "max_target_nll_delta",
        "mean_target_nll_delta",
    ]
    aurocs = {
        name: auroc(labels, [float(row[name]) for row in rows])
        for name in feature_names
    }
    free_divergent = [
        row for row in rows
        if row["free_first_divergence"] != ""
    ]
    flipped = [row for row in rows if row["answer_flip"]]
    summary = {
        "num_records": len(rows),
        "num_answer_flips": len(flipped),
        "answer_flip_rate": len(flipped) / max(len(rows), 1),
        "num_free_divergent": len(free_divergent),
        "free_divergence_rate": len(free_divergent) / max(len(rows), 1),
        "mean_free_first_divergence_on_flips": _mean([
            float(row["free_first_divergence"])
            for row in flipped
            if row["free_first_divergence"] != ""
        ]),
        "feature_auroc_for_answer_flip": aurocs,
    }
    return rows, summary


def write_analysis(records: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Any]:
    rows, summary = summarize_records(records)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(output_path / "summary.json", summary)

    csv_path = ensure_parent(output_path / "record_features.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    return summary


def analyze_trace_file(
    trace_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    skip_bad_lines: bool = False,
) -> dict[str, Any]:
    records = list(read_jsonl(trace_path, skip_bad_lines=skip_bad_lines))
    if output_dir is None:
        output_dir = Path(trace_path).parent / "analysis"
    return write_analysis(records, output_dir)
