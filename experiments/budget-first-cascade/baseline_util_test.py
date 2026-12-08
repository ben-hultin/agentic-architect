import json
from pathlib import Path

from baseline_util import load_baseline

REPO_BASELINE = (
    Path(__file__).resolve().parents[1] / "cost-per-verified-success" / "results_cost" / "runs.jsonl"
)


def test_missing_baseline_is_distinct_from_an_empty_overlap(tmp_path):
    assert load_baseline(tmp_path / "missing.jsonl", {"alpha"}) is None
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_baseline(empty, {"alpha"}) == []


def test_baseline_groups_one_independent_model(tmp_path):
    path = tmp_path / "runs.jsonl"
    rows = [
        _row("budget", "alpha", True, 10, 2, 0.01),
        _row("budget", "beta", False, 30, 4, 0.02),
        _row("cheap", "other", True, 99, 99, 9.0),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    groups = load_baseline(path, {"alpha", "beta"})
    assert groups is not None
    assert len(groups) == 1
    group = groups[0]
    assert group.name == "budget"
    assert group.n == 2
    assert group.verified == 1
    assert group.input_tokens == 40
    assert group.output_tokens == 6
    assert group.total_token_cost_usd == 0.03
    assert group.token_cpvs == 0.03


def test_repo_cost_log_has_the_three_models():
    groups = load_baseline(REPO_BASELINE, {"invoice_due_after_stacked_adjustments"})
    assert groups is not None
    assert {group.name for group in groups} == {"budget", "cheap", "frontier"}


def _row(model: str, task_id: str, verified: bool, inp: int, out: int, cost: float) -> dict:
    return {
        "model_key": model,
        "task_id": task_id,
        "verified": verified,
        "input_tokens": inp,
        "output_tokens": out,
        "token_cost_usd": cost,
    }
