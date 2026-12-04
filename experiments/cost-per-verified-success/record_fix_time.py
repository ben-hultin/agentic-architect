#!/usr/bin/env python3
"""Record human fix minutes on a run after the fact."""

from argparse import ArgumentParser
from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from log_util import read_jsonl, update_human_fix_minutes


def parse_args():
    parser = ArgumentParser(description="Attach human fix minutes to a logged run")
    parser.add_argument("--log", required=True, help="Path to runs.jsonl")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--trial", type=int, default=None)
    return parser.parse_args()


def resolve_run_id(log_path: Path, args) -> str:
    if args.run_id:
        return args.run_id
    if args.task is None or args.model is None or args.trial is None:
        raise SystemExit("provide --run-id, or all of --task --model --trial")
    matches = [
        row
        for row in read_jsonl(log_path)
        if row.task_id == args.task and row.model_key == args.model and row.trial_index == args.trial
    ]
    if len(matches) != 1:
        raise SystemExit(f"expected 1 matching run, found {len(matches)}")
    return matches[0].run_id


def main() -> int:
    args = parse_args()
    if args.minutes < 0:
        raise SystemExit("minutes must be >= 0")
    log_path = Path(args.log)
    run_id = resolve_run_id(log_path, args)
    updated = update_human_fix_minutes(log_path, run_id, args.minutes)
    print(
        f"Set human_fix_minutes={updated.human_fix_minutes} on {updated.run_id} "
        f"({updated.model_key}/{updated.task_id} trial {updated.trial_index})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
