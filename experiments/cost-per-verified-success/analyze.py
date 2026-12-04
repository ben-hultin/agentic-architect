#!/usr/bin/env python3
"""Recompute CPVS tables from an existing JSONL log."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from chart_util import write_analysis_outputs
from config_util import load_config
from log_util import read_jsonl


def parse_args():
    parser = ArgumentParser(description="Analyze cost-per-verified-success logs")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--log", default=None, help="JSONL log path (default: <out-dir>/runs.jsonl)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--hourly-rate",
        type=float,
        default=None,
        help="Override config human_hourly_rate_usd",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Label the summary as mock/dry-run data",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    out_dir = Path(args.out_dir) if args.out_dir else root / config.output_dir
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    log_path = Path(args.log) if args.log else out_dir / "runs.jsonl"
    if not log_path.is_absolute():
        log_path = root / log_path
    runs = read_jsonl(log_path)
    if not runs:
        raise SystemExit(f"no runs in {log_path}")
    hourly_rate = args.hourly_rate if args.hourly_rate is not None else config.human_hourly_rate_usd
    write_analysis_outputs(
        out_dir=out_dir,
        runs=runs,
        config=config,
        hourly_rate=hourly_rate,
        dry_run=args.dry_run,
    )
    print(f"Analyzed {len(runs)} runs at ${hourly_rate:.0f}/hr")
    print(f"Summary: {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
