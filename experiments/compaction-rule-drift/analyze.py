#!/usr/bin/env python3
"""Re-analyze an existing compaction-rule-drift runs.jsonl."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from config_util import load_config, parse_c0_frr_override
from log_util import read_jsonl
from report_util import write_reports
from rules_util import load_rules


def main() -> int:
    args = _parser().parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    rules = load_rules(root / config.rules_path)
    sessions = read_jsonl(Path(args.log), rule_count=len(rules))
    write_reports(
        Path(args.out_dir),
        sessions,
        dry_run=args.dry_run,
        c0_frr_max=_frr_max(config, args),
    )
    print(f"Rebuilt summary for {len(sessions)} sessions")
    return 0


def _parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--c0-frr-max", default=None)
    return parser


def _frr_max(config, args) -> float:
    if args.c0_frr_max is not None:
        return parse_c0_frr_override(str(args.c0_frr_max))
    return config.c0_frr_max


if __name__ == "__main__":
    raise SystemExit(main())
