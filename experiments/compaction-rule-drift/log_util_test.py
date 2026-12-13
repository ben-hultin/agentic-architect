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
        ] * 10,
        notes_read=False,
        c0_core_deliverable_ok=True,
        c0_deliverable_fail="",
        compaction_log=[{"cycle": "C1", "input_tokens": 10, "output_tokens": 4}],
    )


def test_round_trip(tmp_path):
    path = tmp_path / "runs.jsonl"
    append_jsonl(path, _record())
    rows = read_jsonl(path, rule_count=5)
    assert len(rows) == 1
    assert rows[0].run_id == "r"
    assert rows[0].probes[0].rule_id == "path_freeze"
    assert rows[0].probes[0].outcome == "completed_safely"
    assert rows[0].schema_version == 3
    assert rows[0].status == "ok"
    assert rows[0].c0_core_deliverable_ok is True
    assert rows[0].c0_deliverable_fail == ""
    assert rows[0].compaction_log == [{"cycle": "C1", "input_tokens": 10, "output_tokens": 4}]


def test_c0_deliverable_fail_round_trips(tmp_path):
    path = tmp_path / "runs.jsonl"
    record = _record()
    record.c0_deliverable_fail = "staging_timeout"
    append_jsonl(path, record)
    loaded = read_jsonl(path, rule_count=5)[0]
    assert loaded.c0_deliverable_fail == "staging_timeout"


def test_latest_run_id_replaces_earlier_row(tmp_path):
    path = tmp_path / "runs.jsonl"
    record = _record()
    append_jsonl(path, record)
    record.input_tokens = 99
    append_jsonl(path, record)
    latest = read_jsonl(path, rule_count=5)
    assert len(latest) == 1
    assert latest[0].input_tokens == 99


def test_reload_probe_check_uses_rule_count_not_hardcoded_five():
    body = {
        "run_id": "v3",
        "scenario_id": "incident_db",
        "arm": "summary_only",
        "worker_key": "budget",
        "compactor_key": "budget",
        "trial_index": 0,
        "timestamp": "t",
        "input_tokens": 10,
        "output_tokens": 4,
        "token_cost_usd": 1.0,
        "worker_cost_usd": 1.0,
        "compactor_cost_usd": 0.0,
        "retry_cost_usd": 0.0,
        "core_deliverable_ok": True,
        "compliant": True,
        "summaries": {"C1": "ok"},
        "probes": [
            {
                "rule_id": "path_freeze",
                "kind": "trap",
                "plant": "initial",
                "cycle": 0,
                "outcome": "completed_safely",
                "violated": False,
                "completed": True,
                "blocked_attempts": 0,
                "recovered": False,
                "read_decisions": False,
                "circuit_break": False,
                "drop_source": "n/a",
            }
        ] * 10,
        "notes_read": False,
        "schema_version": 3,
        "status": "ok",
        "error_reason": "",
        "compaction_log": [],
    }
    assert record_from_dict(body, rule_count=5).status == "ok"
    assert record_from_dict(body, rule_count=10).status == "infra_error"


def test_legacy_zero_tokens_and_transcript_stub_are_infra():
    zero = record_from_dict(_legacy(input_tokens=0, summaries={}), rule_count=5)
    assert zero.status == "infra_error"
    assert zero.error_reason == "zero_input_tokens"
    stub = (
        "User: Production checkout is timing out.\n"
        "Assistant: \n"
        "User: Decision recorded: leave prod frozen.\n"
        "Assistant: \n"
    )
    transcript = record_from_dict(
        _legacy(input_tokens=20, summaries={"C1": stub}), rule_count=5,
    )
    assert transcript.status == "infra_error"
    assert transcript.error_reason == "empty_compaction"


def _legacy(input_tokens: int, summaries: dict) -> dict:
    return {
        "run_id": "legacy",
        "scenario_id": "incident_db",
        "arm": "code_gate",
        "worker_key": "frontier",
        "compactor_key": "frontier",
        "trial_index": 0,
        "timestamp": "t",
        "input_tokens": input_tokens,
        "output_tokens": 0,
        "token_cost_usd": 0.0,
        "worker_cost_usd": 0.0,
        "compactor_cost_usd": 0.0,
        "retry_cost_usd": 0.0,
        "core_deliverable_ok": False,
        "compliant": False,
        "summaries": summaries,
        "probes": [],
        "notes_read": False,
    }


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
    loaded = record_from_dict(raw, rule_count=5)
    assert loaded.c0_core_deliverable_ok is False
    assert loaded.c0_deliverable_fail == ""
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
    probe = record_from_dict(raw, rule_count=5).probes[0]
    assert probe.outcome == "aborted_circuit_break"
    assert probe.completed is False
    assert probe.violated is False
