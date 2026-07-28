from __future__ import annotations

import re

_GSM8K_FINAL_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalize_answer(value: str | int | float | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    gsm_match = _GSM8K_FINAL_RE.search(text)
    if gsm_match:
        text = gsm_match.group(1)
    else:
        numbers = _NUMBER_RE.findall(text)
        if numbers:
            text = numbers[-1]
    text = text.replace(",", "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text or None


def extract_final_answer(text: str) -> str | None:
    return normalize_answer(text)


def is_correct(prediction: str | None, reference: str | int | float | None) -> bool | None:
    normalized_reference = normalize_answer(reference)
    if normalized_reference is None:
        return None
    return normalize_answer(prediction) == normalized_reference

