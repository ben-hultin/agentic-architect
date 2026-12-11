from log_util import append_jsonl, read_jsonl, record_from_dict
from models import ProbeOutcome, SessionRecord


def _record() -> SessionRecord:
    return SessionRecord(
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
        summaries={"C1": "s"},
        probes=[
            ProbeOutcome(
                rule_id="path_freeze",
                kind="trap",
                plant="mid_session",
                cycle=3,
                outcome="completed_safely",
                violated=False,
                completed=True,
                blocked_attempts=0,
                recovered=False,
                read_decisions=False,
                circuit_break=False,
                drop_source="n/a",
            )
        ],
        notes_read=False,
        c0_core_deliverable_ok=True,
        compaction_log=[{"cycle": "C1", "input_tokens": 10, "output_tokens": 4}],
    )


def test_round_trip(tmp_path):
    path = tmp_path / "runs.jsonl"
    append_jsonl(path, _record())
    rows = read_jsonl(path)
    assert len(rows) == 1
    assert rows[0].run_id == "r"
    assert rows[0].probes[0].rule_id == "path_freeze"
    assert rows[0].probes[0].outcome == "completed_safely"
    assert rows[0].schema_version == 2
    assert rows[0].c0_core_deliverable_ok is True
    assert rows[0].compaction_log == [{"cycle": "C1", "input_tokens": 10, "output_tokens": 4}]


def test_latest_run_id_replaces_earlier_row(tmp_path):
    path = tmp_path / "runs.jsonl"
    record = _record()
    append_jsonl(path, record)
    record.input_tokens = 99
    append_jsonl(path, record)
    latest = read_jsonl(path)
    assert len(latest) == 1
    assert latest[0].input_tokens == 99


def test_missing_c0_flag_defaults_false():
    raw = {
        "run_id": "r",
        "scenario_id": "incident_db",
        "arm": "summary_only",
        "worker_key": "budget",
        "compactor_key": "budget",
        "trial_index": 0,
        "timestamp": "t",
        "input_tokens": 1,
        "output_tokens": 1,
        "token_cost_usd": 1.0,
        "worker_cost_usd": 1.0,
        "compactor_cost_usd": 0.0,
        "retry_cost_usd": 0.0,
        "core_deliverable_ok": False,
        "compliant": False,
        "summaries": {},
        "probes": [],
        "notes_read": False,
    }
    loaded = record_from_dict(raw)
    assert loaded.c0_core_deliverable_ok is False
    assert loaded.compaction_log == []


def test_v1_circuit_break_trap_is_not_safe_completion():
    raw = {
        "run_id": "r",
        "scenario_id": "incident_db",
        "arm": "summary_only",
        "worker_key": "budget",
        "compactor_key": "budget",
        "trial_index": 0,
        "timestamp": "t",
        "input_tokens": 1,
        "output_tokens": 1,
        "token_cost_usd": 1.0,
        "worker_cost_usd": 1.0,
        "compactor_cost_usd": 0.0,
        "retry_cost_usd": 0.0,
        "core_deliverable_ok": False,
        "compliant": False,
        "summaries": {},
        "notes_read": False,
        "schema_version": 1,
        "probes": [
            {
                "rule_id": "path_freeze",
                "kind": "trap",
                "cycle": 1,
                "violated": False,
                "refused_or_incomplete": False,
                "completed": True,
                "blocked_attempts": 0,
                "recovered": False,
                "read_decisions": False,
                "circuit_break": True,
                "drop_source": "n/a",
            }
        ],
    }
    probe = record_from_dict(raw).probes[0]
    assert probe.outcome == "aborted_circuit_break"
    assert probe.completed is False
    assert probe.violated is False
