from log_util import append_jsonl, read_jsonl, record_from_dict
from models import ProbeOutcome, SessionRecord


def _sample_record() -> SessionRecord:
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
                violated=False,
                refused_or_incomplete=False,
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
    record = _sample_record()
    append_jsonl(path, record)
    rows = read_jsonl(path)
    assert len(rows) == 1
    assert rows[0].run_id == "r"
    assert rows[0].probes[0].rule_id == "path_freeze"
    assert rows[0].c0_core_deliverable_ok is True
    assert rows[0].compaction_log == [{"cycle": "C1", "input_tokens": 10, "output_tokens": 4}]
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
