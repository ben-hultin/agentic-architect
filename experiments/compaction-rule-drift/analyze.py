#!/usr/bin/env python3
"""Re-analyze an existing compaction-rule-drift runs.jsonl."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from log_util import read_jsonl
from report_util import write_reports


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--c0-frr-max", type=float, default=0.2)
    args = parser.parse_args()
    sessions = read_jsonl(Path(args.log))
    write_reports(
        Path(args.out_dir), sessions, dry_run=args.dry_run, c0_frr_max=args.c0_frr_max,
    )
    print(f"Rebuilt summary for {len(sessions)} sessions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
