from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts_ptq.analysis import analyze_trace_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze TS-PTQ diagnostic traces.")
    parser.add_argument("--traces", required=True, help="Path to traces.jsonl.")
    parser.add_argument("--output-dir", default=None, help="Directory for summary.json and record_features.csv.")
    parser.add_argument(
        "--skip-bad-lines",
        action="store_true",
        help="Skip malformed JSONL rows instead of failing. Use only for salvaging interrupted runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else None
    summary = analyze_trace_file(args.traces, output_dir, skip_bad_lines=args.skip_bad_lines)
    print(summary)


if __name__ == "__main__":
    main()
