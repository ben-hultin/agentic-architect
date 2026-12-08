#!/usr/bin/env python3
"""Run scheduled-agent job scenarios and log silent vs loud outcomes."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from chart_util import write_analysis_outputs
from config_util import load_config
from runner_util import run_experiment
from tasks_util import load_tasks


def parse_args():
    parser = ArgumentParser(description="Silent failures in scheduled agents")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--tasks", default="tasks/task_set.yaml")
    parser.add_argument("--out-dir", default=None, help="Override config output_dir")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use the mock model. No network, no API keys.",
    )
    parser.add_argument(
        "--simulate-detection-time",
        action="store_true",
        help="Fill silent runs with deterministic fake detection hours (demo only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    tasks = load_tasks(root / args.tasks)
    out_dir = Path(args.out_dir) if args.out_dir else root / config.output_dir
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    log_path = out_dir / "runs.jsonl"
    records = run_experiment(
        tasks=tasks,
        config=config,
        log_path=log_path,
        dry_run=args.dry_run,
        simulate_detection_time=args.simulate_detection_time,
    )
    write_analysis_outputs(
        out_dir=out_dir,
        runs=records,
        config=config,
        dry_run=args.dry_run,
    )
    true_ok = sum(1 for row in records if row.outcome == "true_success")
    silent = sum(1 for row in records if row.outcome == "silent_failure")
    print(f"Wrote {len(records)} runs ({true_ok} true success, {silent} silent) to {log_path}")
    print(f"Summary: {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())