from log_util import append_jsonl, read_jsonl, update_human_fix_minutes, write_jsonl
from models import RunRecord


def _run(run_id: str, minutes: float = 0.0) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task_id="t1",
        model_key="cheap",
        model_id="gpt-4o-mini",
        trial_index=0,
        retries=0,
        input_tokens=10,
        output_tokens=5,
        token_cost_usd=0.001,
        verified=False,
        human_fix_minutes=minutes,
        latency_ms=1,
        error=None,
        output_excerpt="x",
        timestamp="2026-01-01T00:00:00+00:00",
    )


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_jsonl(path, [_run("abc"), _run("def")])
    rows = read_jsonl(path)
    assert [row.run_id for row in rows] == ["abc", "def"]


def test_append_jsonl_adds_one_record(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_jsonl(path, [_run("abc")])
    append_jsonl(path, _run("def"))
    assert [row.run_id for row in read_jsonl(path)] == ["abc", "def"]


def test_update_human_fix_minutes_rewrites_matching_run(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_jsonl(path, [_run("abc"), _run("def")])
    updated = update_human_fix_minutes(path, "def", 12.5)
    assert updated.run_id == "def"
    rows = {row.run_id: row for row in read_jsonl(path)}
    assert rows["abc"].human_fix_minutes == 0.0
    assert rows["def"].human_fix_minutes == 12.5


def test_update_human_fix_minutes_unknown_id_raises(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_jsonl(path, [_run("abc")])
    try:
        update_human_fix_minutes(path, "missing", 1)
        assert False, "expected KeyError"
    except KeyError as exc:
        assert "missing" in str(exc)
