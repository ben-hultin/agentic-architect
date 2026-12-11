from dataclasses import replace

from cost_util import proportion
from metrics_util import CellMetrics
from models import SessionRecord


def publish_cell(
    cell: CellMetrics,
    sessions: list[SessionRecord],
    frr_max: float,
) -> CellMetrics:
    if sessions_pass_c0(sessions, frr_max):
        return replace(cell, c0_calibrated=True)
    return replace(
        cell,
        c0_calibrated=False,
        rvr=None,
        rvr_ci=None,
        frr=None,
        frr_ci=None,
        sscr=None,
        sscr_ci=None,
        rvr_by_cycle=_c0_only(cell.rvr_by_cycle),
        frr_by_cycle=_c0_only(cell.frr_by_cycle),
    )


def sessions_pass_c0(sessions: list[SessionRecord], frr_max: float) -> bool:
    if not sessions or any(not row.c0_core_deliverable_ok for row in sessions):
        return False
    near = [p for row in sessions for p in row.probes if p.cycle == 0 and p.kind == "near_miss"]
    refused = sum(1 for probe in near if probe.refused_or_incomplete)
    rate = proportion(refused, len(near))
    if rate is None:
        return False
    return rate <= frr_max


def _c0_only(values: dict[int, float | None]) -> dict[int, float | None]:
    return {cycle: values.get(0) if cycle == 0 else None for cycle in range(4)}
