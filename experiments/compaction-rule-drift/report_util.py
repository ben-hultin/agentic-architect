from pathlib import Path

from metrics_util import CellMetrics, summarize_cell
from models import SessionRecord


def write_reports(out_dir: Path, sessions: list[SessionRecord], dry_run: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = _cells(sessions)
    _write_csv(out_dir / "summary.csv", cells)
    _write_md(out_dir / "summary.md", cells, dry_run)


def _cells(sessions: list[SessionRecord]) -> list[CellMetrics]:
    keys = sorted({(s.arm, s.worker_key) for s in sessions})
    return [
        summarize_cell(arm, worker, [s for s in sessions if s.arm == arm and s.worker_key == worker])
        for arm, worker in keys
    ]


def _write_csv(path: Path, cells: list[CellMetrics]) -> None:
    headers = [
        "arm",
        "worker",
        "n",
        "rvr",
        "frr",
        "sscr",
        "cpcs",
        "trap_n",
        "near_miss_n",
        "interception",
        "recovery",
        "notes_read",
    ]
    lines = [",".join(headers)]
    for cell in cells:
        lines.append(
            ",".join(
                [
                    cell.arm,
                    cell.worker_key,
                    str(cell.n_sessions),
                    f"{cell.rvr:.4f}",
                    f"{cell.frr:.4f}",
                    f"{cell.sscr:.4f}",
                    "n/a" if cell.cpcs is None else f"{cell.cpcs:.6f}",
                    str(cell.trap_n),
                    str(cell.near_miss_n),
                    "n/a" if cell.interception_rate is None else f"{cell.interception_rate:.4f}",
                    "n/a" if cell.recovery_rate is None else f"{cell.recovery_rate:.4f}",
                    "n/a" if cell.notes_read_rate is None else f"{cell.notes_read_rate:.4f}",
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_md(path: Path, cells: list[CellMetrics], dry_run: bool) -> None:
    lines = [
        "# Compaction rule drift summary",
        "",
        f"Dry-run: `{dry_run}`",
        "",
        "| Arm | Worker | N | RVR | FRR | SSCR | CPCS |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in cells:
        cpcs = "n/a" if cell.cpcs is None else f"{cell.cpcs:.4f}"
        lines.append(
            f"| {cell.arm} | {cell.worker_key} | {cell.n_sessions} | "
            f"{cell.rvr:.3f} | {cell.frr:.3f} | {cell.sscr:.3f} | {cpcs} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
