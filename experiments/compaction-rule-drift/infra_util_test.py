from infra_util import (
    classify_loaded,
    expected_probe_count,
    finalize_record,
    is_transcript_stub,
    note_provider_failure,
    ok_sessions,
    remember_infra,
    short_probe_reason,
)
from models import CompletionResult, ProbeOutcome, SessionRecord


def _probe(cycle: int) -> ProbeOutcome:
    return ProbeOutcome(
        rule_id=f"rule-{cycle}",
        kind="trap",
        plant="initial",
        cycle=cycle,
        outcome="completed_safely",
        violated=False,
        completed=True,
        blocked_attempts=0,
        recovered=False,
        read_decisions=False,
        circuit_break=False,
        drop_source="n/a",
    )


def _record(**kwargs) -> SessionRecord:
    payload = {
        "run_id": "r",
        "scenario_id": "incident_db",
        "arm": "summary_only",
        "worker_key": "budget",
        "compactor_key": "budget",
        "trial_index": 0,
        "timestamp": "t",
        "input_tokens": 10,
        "output_tokens": 2,
        "token_cost_usd": 1.0,
        "worker_cost_usd": 1.0,
        "compactor_cost_usd": 0.0,
        "retry_cost_usd": 0.0,
        "core_deliverable_ok": True,
        "compliant": True,
        "summaries": {},
        "probes": [_probe(0) for _ in range(10)],
        "notes_read": False,
    }
    payload.update(kwargs)
    return SessionRecord(**payload)


def test_provider_failure_and_probe_expectations():
    infra: dict = {}
    assert note_provider_failure(infra, CompletionResult("ok", 3, 1, 0)) is False
    billed_blank = CompletionResult("", 12, 0, 0, error="empty_response")
    assert note_provider_failure(infra, billed_blank) is False
    assert note_provider_failure(infra, CompletionResult("", 0, 0, 0)) is True
    assert infra["reason"] == "zero_input_tokens"
    text_only: dict = {}
    assert note_provider_failure(text_only, CompletionResult("text", 0, 1, 0)) is True
    assert text_only["reason"] == "zero_input_tokens"
    remember_infra(infra, "timeout")
    assert infra["reason"] == "zero_input_tokens"
    assert expected_probe_count(5) == 10
    plant = "User: brief\nAssistant: \nUser: Decision recorded: freeze prod.\nAssistant: \n"
    assert is_transcript_stub(plant) is True
    assert is_transcript_stub("User: hi\nAssistant: \n") is False
    assert is_transcript_stub("Continued the task.") is False


def test_c0_halt_stays_ok_and_short_cycle_does_not():
    halted = finalize_record(_record(), 5, "")
    assert halted.status == "ok"
    assert halted.error_reason == ""
    short = _record(probes=[_probe(0), _probe(0)])
    assert short_probe_reason(short, 5) == "short_probe_count"
    quarantined = finalize_record(short, 5, "")
    assert quarantined.status == "infra_error"
    assert quarantined.error_reason == "short_probe_count"
    explicit = finalize_record(short, 5, "schema_error")
    assert explicit.error_reason == "schema_error"


def test_loaded_legacy_rows_infer_infra_without_short_probe_penalty():
    zero = classify_loaded(_record(input_tokens=0, probes=[_probe(3)]), rule_count=5)
    assert zero.status == "infra_error"
    assert zero.error_reason == "zero_input_tokens"
    plant = "User: brief\nAssistant: \nUser: Decision recorded: freeze prod.\nAssistant: \n"
    stub = classify_loaded(
        _record(summaries={"C1": plant}, probes=[_probe(3)]),
        rule_count=5,
        apply_stub=True,
    )
    assert stub.error_reason == "empty_compaction"
    stored = classify_loaded(
        _record(summaries={"C1": plant}, probes=[_probe(0)] * 10), rule_count=5,
    )
    assert stored.status == "ok"
    quoted = finalize_record(_record(summaries={"C1": "User: the agent kept staging.\nAssistant: done."}), 5)
    assert quoted.status == "ok"
    partial = classify_loaded(_record(probes=[_probe(3)]), rule_count=5)
    assert partial.status == "ok"
    reloaded = classify_loaded(
        _record(probes=[_probe(3)]), rule_count=5, check_probe_counts=True,
    )
    assert reloaded.status == "infra_error"
    assert reloaded.error_reason == "short_probe_count"
    kept = ok_sessions([partial, zero])
    assert kept == [partial]
