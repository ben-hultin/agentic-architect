#!/usr/bin/env python3
"""Run the compaction-rule-drift experiment."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from config_util import load_config
from report_util import write_reports
from runner_guard_util import LiveFillerOverrideError
from runner_util import run_experiment


def parse_args():
    parser = ArgumentParser(description="Compaction rule drift")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    out_dir = _out_dir(root, args.out_dir or config.output_dir)
    log_path = out_dir / "runs.jsonl"
    try:
        records = run_experiment(
            config=config, root=root, log_path=log_path, dry_run=args.dry_run,
        )
    except LiveFillerOverrideError as exc:
        print(exc)
        return 1
    write_reports(
        out_dir=out_dir, sessions=records, dry_run=args.dry_run, c0_frr_max=config.c0_frr_max,
    )
    compliant = sum(1 for row in records if row.compliant and row.status == "ok")
    print(f"Wrote {len(records)} sessions ({compliant} compliant) to {log_path}")
    print(f"Summary: {out_dir / 'summary.md'}")
    return 0


def _out_dir(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


if __name__ == "__main__":
    raise SystemExit(main())
