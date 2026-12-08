#!/usr/bin/env python3
"""Re-analyze an existing JSONL log at a different labor or incident rate."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from chart_util import write_analysis_outputs
from config_util import load_config
from log_util import read_jsonl


def parse_args():
    parser = ArgumentParser(description="Re-analyze silent-failure runs")
    parser.add_argument("--log", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--hourly-rate", type=float, default=None)
    parser.add_argument("--incident-usd", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Label summary as dry-run in the markdown header.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = root / log_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    runs = read_jsonl(log_path)
    write_analysis_outputs(
        out_dir=out_dir,
        runs=runs,
        config=config,
        hourly_rate=args.hourly_rate,
        incident_usd=args.incident_usd,
        dry_run=args.dry_run,
    )
    print(f"Analyzed {len(runs)} runs into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())