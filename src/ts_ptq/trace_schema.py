from __future__ import annotations

from typing import Any, TypedDict


class GenerationTrace(TypedDict):
    token_ids: list[int]
    text: str
    output_tokens: int
    eos_reached: bool


class DiagnosticRecord(TypedDict, total=False):
    id: str
    question: str
    reference_answer: str | None
    fp16: dict[str, Any]
    quantized: dict[str, Any]
    divergence: dict[str, Any]
    token_metrics: list[dict[str, Any]]
    risk_summary: dict[str, float]

