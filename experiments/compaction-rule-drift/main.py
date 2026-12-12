#!/usr/bin/env python3
"""HTTP-style trigger entrypoint sharing run_experiment with the CLI runner."""

from pathlib import Path

from path_util import ensure_sys_path

ensure_sys_path()

from config_util import load_config
from report_util import write_reports
from runner_guard_util import LiveFillerOverrideError
from runner_util import run_experiment


def handle_request(config_name: str = "config_pilot.yaml", dry_run: bool = True) -> dict:
    root = Path(__file__).resolve().parent
    config = load_config(root / config_name)
    out_dir = root / config.output_dir
    log_path = out_dir / "runs.jsonl"
    records = run_experiment(config=config, root=root, log_path=log_path, dry_run=dry_run)
    write_reports(
        out_dir=out_dir, sessions=records, dry_run=dry_run, c0_frr_max=config.c0_frr_max,
    )
    return {
        "sessions": len(records),
        "compliant": sum(1 for row in records if row.compliant and row.status == "ok"),
        "log_path": str(log_path),
    }


def main() -> int:
    try:
        result = handle_request()
    except LiveFillerOverrideError as exc:
        print(exc)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
