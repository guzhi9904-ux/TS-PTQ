from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts_ptq.config import get_section, load_config
from ts_ptq.datasets import load_problem_records
from ts_ptq.fake_quant import FakeQuantConfig, apply_fake_quantization
from ts_ptq.io import write_json, write_jsonl
from ts_ptq.models import encode_prompt, load_model_bundle
from ts_ptq.trace_runner import iter_diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FP16 vs fake-quant trajectory diagnostics.")
    parser.add_argument("--config", required=True, help="Path to a YAML diagnostic config.")
    parser.add_argument("--limit", type=int, default=None, help="Override data.limit for a quick smoke run.")
    parser.add_argument("--quant-method", default=None, help="Override quantization.method.")
    parser.add_argument("--weight-bits", type=int, default=None, help="Override quantization.weight_bits.")
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _calibration_batches(records, tokenizer, model_config, calibration_config):
    max_length = int(calibration_config.get("max_length", 1024))
    for record in records:
        ids = encode_prompt(
            tokenizer,
            record.question,
            system_prompt=model_config.get("system_prompt"),
            enable_thinking=model_config.get("enable_thinking"),
        )
        yield ids[:, :max_length]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_config = get_section(config, "run")
    model_config = get_section(config, "model")
    student_config = {**model_config, **get_section(config, "student")}
    data_config = dict(get_section(config, "data"))
    quant_config_map = dict(get_section(config, "quantization"))
    metric_config = get_section(config, "metrics")
    calibration_config = get_section(config, "calibration")

    if args.limit is not None:
        data_config["limit"] = args.limit
    if args.quant_method is not None:
        quant_config_map["method"] = args.quant_method
        quant_config_map["label"] = args.quant_method
    if args.weight_bits is not None:
        quant_config_map["weight_bits"] = args.weight_bits

    output_dir = Path(run_config.get("output_dir", Path("outputs") / run_config.get("name", "diagnostic")))
    output_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(int(run_config.get("seed", 0)))

    records = load_problem_records(data_config)
    teacher = load_model_bundle(model_config)
    student = load_model_bundle(student_config)

    quant_config = FakeQuantConfig.from_mapping(quant_config_map)
    calibration_records = records
    if calibration_config:
        calibration_data_config = {**data_config, **calibration_config}
        calibration_records = load_problem_records(calibration_data_config)
    calibration_batches = None
    if quant_config.method.lower() == "fake_awq":
        calibration_batches = _calibration_batches(
            calibration_records,
            student.tokenizer,
            model_config,
            calibration_config,
        )
    quant_summary = apply_fake_quantization(
        student.model,
        quant_config,
        calibration_batches=calibration_batches,
    )

    resolved_config = {
        **config,
        "run": run_config,
        "model": model_config,
        "student": student_config,
        "data": data_config,
        "quantization": quant_config_map,
        "metrics": metric_config,
        "calibration": calibration_config,
    }
    write_json(output_dir / "config.resolved.json", resolved_config)
    write_json(output_dir / "quant_summary.json", quant_summary)
    trace_path = output_dir / "traces.jsonl"
    write_jsonl(
        trace_path,
        iter_diagnostics(
            teacher,
            student,
            records,
            run_config=run_config,
            model_config=model_config,
            metric_config=metric_config,
            quant_summary=quant_summary,
        ),
    )
    print(f"wrote traces: {trace_path}")


if __name__ == "__main__":
    main()
