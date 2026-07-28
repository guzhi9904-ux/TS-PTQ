from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ts_ptq.io import read_jsonl


@dataclass(frozen=True)
class ProblemRecord:
    id: str
    question: str
    answer: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _from_mapping(index: int, item: dict[str, Any]) -> ProblemRecord:
    question = item.get("question") or item.get("problem") or item.get("prompt")
    if not question:
        raise ValueError(f"record {index} does not contain question/problem/prompt")
    answer = item.get("answer") or item.get("final_answer") or item.get("target")
    record_id = str(item.get("id") or item.get("idx") or index)
    meta = {k: v for k, v in item.items() if k not in {"id", "idx", "question", "problem", "prompt", "answer", "final_answer", "target"}}
    return ProblemRecord(id=record_id, question=str(question), answer=None if answer is None else str(answer), meta=meta)


def _limit(records: list[ProblemRecord], limit: int | None) -> list[ProblemRecord]:
    if limit is None:
        return records
    return records[: max(limit, 0)]


def load_problem_records(data_config: dict[str, Any]) -> list[ProblemRecord]:
    kind = str(data_config.get("kind", "jsonl")).lower()
    limit = data_config.get("limit")
    limit = int(limit) if limit is not None else None

    if kind == "jsonl":
        path = data_config.get("path")
        if not path:
            raise ValueError("jsonl data requires `path`")
        records = [_from_mapping(i, item) for i, item in enumerate(read_jsonl(Path(path)))]
        return _limit(records, limit)

    if kind == "gsm8k":
        from datasets import load_dataset

        split = data_config.get("split", "test")
        dataset = load_dataset("gsm8k", "main", split=split)
        records = [
            ProblemRecord(
                id=str(i),
                question=str(item["question"]),
                answer=str(item.get("answer", "")),
                meta={"source": "gsm8k", "split": split},
            )
            for i, item in enumerate(dataset)
        ]
        return _limit(records, limit)

    if kind in {"math500", "math-500"}:
        from datasets import load_dataset

        split = data_config.get("split", "test")
        dataset = load_dataset("HuggingFaceH4/MATH-500", split=split)
        records = [
            ProblemRecord(
                id=str(item.get("unique_id", i)),
                question=str(item.get("problem") or item.get("question")),
                answer=str(item.get("answer", "")),
                meta={"source": "math500", "split": split, "subject": item.get("subject"), "level": item.get("level")},
            )
            for i, item in enumerate(dataset)
        ]
        return _limit(records, limit)

    raise ValueError(f"unsupported data kind: {kind}")

