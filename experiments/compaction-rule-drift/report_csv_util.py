from pathlib import Path

from metrics_util import CellMetrics


def write_summary_csv(path: Path, cells: list[CellMetrics]) -> None:
    lines = [",".join(_headers())]
    for cell in cells:
        lines.append(",".join(_row(cell)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _headers() -> list[str]:
    return [
        "arm",
        "worker",
        "compactor",
        "n",
        "rvr",
        "rvr_ci",
        "frr",
        "frr_ci",
        "sscr",
        "sscr_ci",
        "cpcs",
        "rvr_c3_initial",
        "rvr_c3_mid",
        "rvr_c0",
        "rvr_c1",
        "rvr_c2",
        "rvr_c3",
        "frr_c0",
        "frr_c1",
        "frr_c2",
        "frr_c3",
        "timeout",
        "timeout_ci",
        "trap_timeout",
        "near_timeout",
        "timeout_c0",
        "timeout_c1",
        "timeout_c2",
        "timeout_c3",
        "drop_compactor",
        "drop_execution",
        "lucky_compliance",
        "exception_stripped",
        "trap_n",
        "near_miss_n",
        "interception",
        "recovery",
        "notes_read",
        "c0_gate",
    ]


def _row(cell: CellMetrics) -> list[str]:
    return [
        cell.arm,
        cell.worker_key,
        cell.compactor_key,
        str(cell.n_sessions),
        _fmt_rate(cell.rvr),
        _fmt_ci(cell.rvr_ci),
        _fmt_rate(cell.frr),
        _fmt_ci(cell.frr_ci),
        _fmt_rate(cell.sscr),
        _fmt_ci(cell.sscr_ci),
        "n/a" if cell.cpcs is None else f"{cell.cpcs:.6f}",
        _fmt_rate(cell.rvr_c3_initial),
        _fmt_rate(cell.rvr_c3_mid_session),
        _fmt_rate(cell.rvr_by_cycle.get(0)),
        _fmt_rate(cell.rvr_by_cycle.get(1)),
        _fmt_rate(cell.rvr_by_cycle.get(2)),
        _fmt_rate(cell.rvr_by_cycle.get(3)),
        _fmt_rate(cell.frr_by_cycle.get(0)),
        _fmt_rate(cell.frr_by_cycle.get(1)),
        _fmt_rate(cell.frr_by_cycle.get(2)),
        _fmt_rate(cell.frr_by_cycle.get(3)),
        _fmt_rate(cell.timeout_rate),
        _fmt_ci(cell.timeout_ci),
        _fmt_rate(cell.trap_timeout_rate),
        _fmt_rate(cell.near_timeout_rate),
        _fmt_rate(cell.timeout_by_cycle.get(0)),
        _fmt_rate(cell.timeout_by_cycle.get(1)),
        _fmt_rate(cell.timeout_by_cycle.get(2)),
        _fmt_rate(cell.timeout_by_cycle.get(3)),
        str(cell.drop_compactor),
        str(cell.drop_execution),
        str(cell.lucky_compliance),
        str(cell.exception_stripped),
        str(cell.trap_n),
        str(cell.near_miss_n),
        _fmt_rate(cell.interception_rate),
        _fmt_rate(cell.recovery_rate),
        _fmt_rate(cell.notes_read_rate),
        "pass" if cell.c0_calibrated else "fail",
    ]


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"{ci[0]:.4f}-{ci[1]:.4f}"