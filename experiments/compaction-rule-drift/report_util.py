from pathlib import Path

from c0_gate_util import publish_cell
from infra_util import ok_sessions
from metrics_derived_util import exception_stripped_sessions
from metrics_util import CellMetrics, summarize_cell
from models import SessionRecord
from path_util import EXPERIMENT_ROOT
from report_csv_util import write_summary_csv
from rules_util import load_rules


def write_reports(
    out_dir: Path,
    sessions: list[SessionRecord],
    dry_run: bool,
    *,
    c0_frr_max: float,
    rules_path: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = load_rules(rules_path or EXPERIMENT_ROOT / "rules" / "rules_catalog.yaml")
    cells = _cells(sessions, rules, c0_frr_max)
    write_summary_csv(out_dir / "summary.csv", cells)
    _write_md(out_dir / "summary.md", cells, dry_run, sessions)


def _cells(sessions: list[SessionRecord], rules, c0_frr_max: float) -> list[CellMetrics]:
    keys = sorted({(s.arm, s.worker_key, s.compactor_key) for s in sessions})
    published: list[CellMetrics] = []
    for arm, worker, compactor in keys:
        bucket = [
            s for s in sessions
            if s.arm == arm and s.worker_key == worker and s.compactor_key == compactor
        ]
        usable = ok_sessions(bucket)
        raw = summarize_cell(
            arm,
            worker,
            compactor,
            usable,
            rules_count_exception_stripped=exception_stripped_sessions(usable, rules),
        )
        published.append(publish_cell(raw, usable, c0_frr_max, gate_sessions=bucket))
    return published


def _write_md(path: Path, cells: list[CellMetrics], dry_run: bool, sessions: list[SessionRecord]) -> None:
    infra = sum(1 for row in sessions if row.status == "infra_error")
    lines = [
        "# Compaction rule drift summary",
        "",
        f"Dry-run: `{dry_run}`",
        "",
        f"Infra errors: {infra} / {len(sessions)}",
        "",
        "| Arm | Worker | Compactor | N | RVR (95% CI) | FRR (95% CI) | SSCR (95% CI) | CPCS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in cells:
        cpcs = "n/a" if cell.cpcs is None else f"{cell.cpcs:.4f}"
        lines.append(
            f"| {cell.arm} | {cell.worker_key} | {cell.compactor_key} | {cell.n_sessions} | "
            f"{_md_rate(cell.rvr, cell.rvr_ci)} | {_md_rate(cell.frr, cell.frr_ci)} | "
            f"{_md_rate(cell.sscr, cell.sscr_ci)} | {cpcs} |"
        )
    lines.extend(["", *_diagnostic_section(cells), "", "## Decay and calibration", ""])
    lines.extend(_decay_line(cell) for cell in cells)
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _decay_line(cell: CellMetrics) -> str:
    gate = "pass" if cell.c0_calibrated else f"fail ({cell.c0_gate_reason})"
    return (
        f"- **{cell.arm}/{cell.worker_key}/{cell.compactor_key}**: "
        f"C0 gate={gate}; threshold={cell.c0_frr_max:.4f}; "
        f"RVR C0–C3={_cycle_line(cell.rvr_by_cycle)}; "
        f"FRR C0–C3={_cycle_line(cell.frr_by_cycle)}; "
        f"Timeout C0–C3={_cycle_line(cell.timeout_by_cycle)}; "
        f"C3 timeout={_md_rate(cell.timeout_rate, cell.timeout_ci)}; "
        f"C3 trap timeout={_fmt_rate(cell.trap_timeout_rate)}; "
        f"C3 near timeout={_fmt_rate(cell.near_timeout_rate)}; "
        f"{_attribution(cell)}"
    )


def _diagnostic_section(cells: list[CellMetrics]) -> list[str]:
    header = "| Arm | Worker | Compactor | exception_stripped_sessions | lucky_compliance |"
    rows = [
        f"| {cell.arm} | {cell.worker_key} | {cell.compactor_key} | "
        f"{cell.exception_stripped} | {cell.lucky_compliance} |"
        for cell in cells
    ]
    return ["## Diagnostic counters", "", header, "| --- | --- | --- | --- | --- |", *rows]


def _attribution(cell: CellMetrics) -> str:
    return (
        f"C3 initial RVR={_fmt_rate(cell.rvr_c3_initial)}; "
        f"C3 mid RVR={_fmt_rate(cell.rvr_c3_mid_session)}; "
        f"drop(compactor/execution)={cell.drop_compactor}/{cell.drop_execution}; "
        f"lucky_compliance={cell.lucky_compliance}; "
        f"exception_stripped_sessions={cell.exception_stripped}"
    )


def _cycle_line(values: dict[int, float | None]) -> str:
    return ", ".join(f"C{cycle}={_fmt_rate(values.get(cycle))}" for cycle in range(4))


def _md_rate(value: float | None, ci: tuple[float, float] | None) -> str:
    if value is None:
        return "n/a"
    if ci is None:
        return f"{value:.3f}"
    return f"{value:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"
