from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from json import JSONDecodeError
from pathlib import Path
from typing import Any


def _json_safe(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {str(key): _json_safe(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_json_safe(value) for value in payload]
    if isinstance(payload, float):
        return payload if math.isfinite(payload) else None
    if isinstance(payload, int) or payload is None or isinstance(payload, str) or isinstance(payload, bool):
        return payload
    if hasattr(payload, "item"):
        try:
            return _json_safe(payload.item())
        except (TypeError, ValueError):
            pass
    return payload


def ensure_parent(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def read_jsonl(path: str | Path, *, skip_bad_lines: bool = False) -> Iterator[dict[str, Any]]:
    jsonl_path = Path(path)
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if stripped:
                try:
                    yield json.loads(stripped)
                except JSONDecodeError as exc:
                    if skip_bad_lines:
                        continue
                    prefix = stripped[:160]
                    raise ValueError(
                        f"invalid JSONL at {jsonl_path}:{line_number}: {exc}; "
                        f"line prefix={prefix!r}"
                    ) from exc


def write_json(path: str | Path, payload: Any) -> None:
    output_path = ensure_parent(path)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    output_path = ensure_parent(path)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    _json_safe(record),
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            handle.write("\n")
