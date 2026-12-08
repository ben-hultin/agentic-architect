#!/usr/bin/env python3
"""Run the budget-first cascade and write the cost summary."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from config_util import load_config
from path_util import resolve_under
from report_util import write_reports
from runner_util import run_experiment
from tasks_util import load_tasks


def parse_args():
    parser = ArgumentParser(description="Budget-first cascade")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--tasks", default=None, help="Override config tasks_path")
    parser.add_argument("--out-dir", default=None, help="Override config output_dir")
    parser.add_argument("--dry-run", action="store_true", help="Use the mock model. No network, no API keys.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    tasks = load_tasks(resolve_under(root, args.tasks or config.tasks_path))
    out_dir = _out_dir(root, args.out_dir or config.output_dir)
    log_path = out_dir / "runs.jsonl"
    records = run_experiment(tasks=tasks, config=config, log_path=log_path, dry_run=args.dry_run)
    write_reports(
        out_dir=out_dir,
        runs=records,
        config=config,
        baseline_path=resolve_under(root, config.baseline_log),
        dry_run=args.dry_run,
    )
    verified = sum(1 for row in records if row.verified)
    print(f"Wrote {len(records)} trials ({verified} verified) to {log_path}")
    print(f"Summary: {out_dir / 'summary.md'}")
    return 0


def _out_dir(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


if __name__ == "__main__":
    raise SystemExit(main())
