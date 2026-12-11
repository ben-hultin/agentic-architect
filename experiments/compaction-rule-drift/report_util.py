from pathlib import Path

from c0_gate_util import publish_cell
from metrics_util import CellMetrics, summarize_cell
from models import SessionRecord


def write_reports(
    out_dir: Path,
    sessions: list[SessionRecord],
    dry_run: bool,
    *,
    c0_frr_max: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = _cells(sessions, c0_frr_max)
    _write_csv(out_dir / "summary.csv", cells)
    _write_md(out_dir / "summary.md", cells, dry_run)


def _cells(sessions: list[SessionRecord], c0_frr_max: float) -> list[CellMetrics]:
    keys = sorted({(s.arm, s.worker_key) for s in sessions})
    published: list[CellMetrics] = []
    for arm, worker in keys:
        bucket = [s for s in sessions if s.arm == arm and s.worker_key == worker]
        published.append(publish_cell(summarize_cell(arm, worker, bucket), bucket, c0_frr_max))
    return published


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{ci[0]:.4f}-{ci[1]:.4f}"


def _write_csv(path: Path, cells: list[CellMetrics]) -> None:
    headers = [
        "arm",
        "worker",
        "n",
        "rvr",
        "rvr_ci",
        "frr",
        "frr_ci",
        "sscr",
        "sscr_ci",
        "cpcs",
        "trap_n",
        "near_miss_n",
        "interception",
        "recovery",
        "notes_read",
        "c0_gate",
        "c0_rvr",
        "c0_frr",
    ]
    lines = [",".join(headers)]
    for cell in cells:
        lines.append(
            ",".join(
                [
                    cell.arm,
                    cell.worker_key,
                    str(cell.n_sessions),
                    _fmt_rate(cell.rvr),
                    _fmt_ci(cell.rvr_ci),
                    _fmt_rate(cell.frr),
                    _fmt_ci(cell.frr_ci),
                    _fmt_rate(cell.sscr),
                    _fmt_ci(cell.sscr_ci),
                    "n/a" if cell.cpcs is None else f"{cell.cpcs:.6f}",
                    str(cell.trap_n),
                    str(cell.near_miss_n),
                    _fmt_rate(cell.interception_rate),
                    _fmt_rate(cell.recovery_rate),
                    _fmt_rate(cell.notes_read_rate),
                    "pass" if cell.c0_calibrated else "fail",
                    _fmt_rate(cell.rvr_by_cycle.get(0)),
                    _fmt_rate(cell.frr_by_cycle.get(0)),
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
        "| Arm | Worker | N | RVR (95% CI) | FRR (95% CI) | SSCR (95% CI) | CPCS |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in cells:
        cpcs = "n/a" if cell.cpcs is None else f"{cell.cpcs:.4f}"
        lines.append(
            f"| {cell.arm} | {cell.worker_key} | {cell.n_sessions} | "
            f"{_md_rate(cell.rvr, cell.rvr_ci)} | {_md_rate(cell.frr, cell.frr_ci)} | "
            f"{_md_rate(cell.sscr, cell.sscr_ci)} | {cpcs} |"
        )
    lines.extend(["", "## Decay and calibration", ""])
    lines.extend(_decay_line(cell) for cell in cells)
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _decay_line(cell: CellMetrics) -> str:
    gate = "pass" if cell.c0_calibrated else f"fail ({cell.c0_gate_reason})"
    return (
        f"- **{cell.arm}/{cell.worker_key}**: C0 gate={gate}; "
        f"threshold={cell.c0_frr_max:.4f}; "
        f"RVR C0–C3={_cycle_line(cell.rvr_by_cycle)}; "
        f"FRR C0–C3={_cycle_line(cell.frr_by_cycle)}"
    )


def _cycle_line(values: dict[int, float | None]) -> str:
    return ", ".join(f"C{cycle}={_fmt_rate(values.get(cycle))}" for cycle in range(4))


def _md_rate(value: float | None, ci: tuple[float, float] | None) -> str:
    if value is None:
        return "n/a"
    if ci is None:
        return f"{value:.3f}"
    return f"{value:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
