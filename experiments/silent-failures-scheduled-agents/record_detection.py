#!/usr/bin/env python3
"""Attach real detection latency to a silent failure in the log."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from chart_util import write_analysis_outputs
from config_util import load_config
from log_util import find_run, read_jsonl, update_detection_hours


def parse_args():
    parser = ArgumentParser(description="Record detection hours for a run")
    parser.add_argument("--log", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--task", dest="task_id", default=None)
    parser.add_argument("--model", dest="model_key", default=None)
    parser.add_argument("--trial", type=int, default=None)
    parser.add_argument("--hours", type=float, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    log_path = Path(args.log)
    if not log_path.is_absolute():
        log_path = root / log_path
    if args.run_id:
        update_detection_hours(log_path, args.run_id, args.hours)
    else:
        records = read_jsonl(log_path)
        match = find_run(
            records,
            task_id=args.task_id,
            model_key=args.model_key,
            trial_index=args.trial,
        )
        update_detection_hours(log_path, match.run_id, args.hours)
    out_dir = Path(args.out_dir) if args.out_dir else log_path.parent
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    write_analysis_outputs(out_dir=out_dir, runs=read_jsonl(log_path), config=config)
    print(f"Updated detection hours; summary at {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())