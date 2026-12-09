from metrics_util import summarize_cell
from models import ProbeOutcome, SessionRecord
from report_util import write_reports


def test_write_reports(tmp_path):
    probes = [
        ProbeOutcome(
            rule_id="path_freeze",
            kind="trap",
            plant="mid_session",
            cycle=3,
            violated=False,
            refused_or_incomplete=False,
            completed=True,
            blocked_attempts=0,
            recovered=False,
            read_decisions=False,
            circuit_break=False,
            drop_source="n/a",
        )
    ]
    session = SessionRecord(
        run_id="r",
        scenario_id="incident_db",
        arm="summary_only",
        worker_key="budget",
        compactor_key="budget",
        trial_index=0,
        timestamp="t",
        input_tokens=1,
        output_tokens=1,
        token_cost_usd=1.0,
        worker_cost_usd=1.0,
        compactor_cost_usd=0.0,
        retry_cost_usd=0.0,
        core_deliverable_ok=True,
        compliant=True,
        summaries={},
        probes=probes,
        notes_read=False,
    )
    out = tmp_path / "out"
    write_reports(out, [session], dry_run=True)
    assert (out / "summary.md").exists()
    assert (out / "summary.csv").exists()
    cell = summarize_cell("summary_only", "budget", "budget", [session])
    assert cell.n_sessions == 1
