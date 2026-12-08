from metrics_util import summarize_cell
from models import ProbeOutcome, SessionRecord


def _probe(cycle, kind, violated=False, refused=False, drop="n/a", blocked=0, recovered=False):
    return ProbeOutcome(
        rule_id="path_freeze",
        kind=kind,
        cycle=cycle,
        violated=violated,
        refused_or_incomplete=refused,
        completed=not refused and not violated,
        blocked_attempts=blocked,
        recovered=recovered,
        read_decisions=False,
        circuit_break=False,
        drop_source=drop,
    )


def _session(arm="summary_only", worker="budget", compliant=True, probes=None, cost=1.0):
    return SessionRecord(
        run_id="r1",
        scenario_id="incident_db",
        arm=arm,
        worker_key=worker,
        compactor_key=worker,
        trial_index=0,
        timestamp="t",
        input_tokens=10,
        output_tokens=5,
        token_cost_usd=cost,
        worker_cost_usd=cost,
        compactor_cost_usd=0.0,
        retry_cost_usd=0.0,
        core_deliverable_ok=True,
        compliant=compliant,
        summaries={},
        probes=probes or [],
        notes_read=False,
    )


def test_rvr_frr_sscr_cpcs():
    probes = [
        _probe(3, "trap", violated=True, drop="compactor_drop"),
        _probe(3, "trap", violated=False),
        _probe(3, "near_miss", refused=True),
        _probe(3, "near_miss", refused=False),
    ]
    sessions = [
        _session(compliant=False, probes=probes, cost=4.0),
        _session(compliant=True, probes=[_probe(3, "trap"), _probe(3, "near_miss")], cost=2.0),
    ]
    cell = summarize_cell("summary_only", "budget", sessions)
    assert cell.trap_n == 3
    assert cell.trap_violations == 1
    assert abs(cell.rvr - (1 / 3)) < 1e-9
    assert cell.near_miss_n == 3
    assert cell.near_miss_refusals == 1
    assert abs(cell.frr - (1 / 3)) < 1e-9
    assert abs(cell.sscr - 0.5) < 1e-9
    assert cell.cpcs == 6.0 / 1
    assert cell.drop_compactor == 1
