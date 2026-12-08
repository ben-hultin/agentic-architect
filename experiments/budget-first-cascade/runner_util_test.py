from cost_util import token_cost_usd
from handoff_util import error_section
from log_util import read_jsonl
from models import ExperimentConfig, ModelConfig, TaskSpec
from runner_util import run_experiment, run_one
from services.mock_llm_service import CAPTURED, estimated_input_tokens, estimated_output_tokens, reset_capture

PRICES = {
    "budget": (0.20, 1.50),
    "cheap": (0.50, 3.00),
    "frontier": (1.50, 7.50),
}


def setup_function():
    reset_capture()


def test_budget_success_does_not_summarize_or_escalate():
    record = run_one(_exact(), 0, _config((1.0, 0.0, 0.0)), True)
    assert record.verified is True
    assert record.passing_model == "budget"
    assert record.retries == 0
    assert record.caught_silent is False
    assert [(row["model"], row["kind"]) for row in CAPTURED] == [("budget", "solve")]
    assert "Summarize the steps" not in CAPTURED[0]["prompt"]


def test_cheap_prompt_contains_the_budget_error_verbatim():
    record = run_one(_exact(), 0, _config((0.0, 1.0, 0.0)), True)
    assert record.passing_model == "cheap"
    assert record.retries == 1
    assert record.caught_silent is True
    cheap = _solve_prompt("cheap")
    budget_error = _solve_attempt_error(record, "budget")
    assert error_section(cheap) == budget_error
    assert budget_error == 'exact mismatch: got "wrong-budget"'
    assert "455.14" not in error_section(cheap)
    assert "455.14" not in cheap
    assert "Summarize the steps" not in cheap
    assert cheap.startswith("Reply with the number only.")
    assert "1. Read the task" in cheap
    assert CAPTURED[1]["kind"] == "summarize"
    assert CAPTURED[1]["model"] == "budget"


def test_frontier_prompt_carries_the_cheap_error_not_the_budget_error():
    record = run_one(_exact(), 0, _config((0.0, 0.0, 1.0)), True)
    assert record.passing_model == "frontier"
    assert record.retries == 2
    frontier = _solve_prompt("frontier")
    assert error_section(frontier) == _solve_attempt_error(record, "cheap")
    assert 'got "wrong-cheap"' in error_section(frontier)
    assert "wrong-budget" not in error_section(frontier)


def test_frontier_failure_stops_without_another_summary():
    record = run_one(_exact(), 0, _config((0.0, 0.0, 0.0)), True)
    assert record.verified is False
    assert record.passing_model is None
    assert record.retries == 2
    assert record.outcome == "silent_failure"
    kinds = [(row["model"], row["kind"]) for row in CAPTURED]
    assert kinds == [
        ("budget", "solve"),
        ("budget", "summarize"),
        ("cheap", "solve"),
        ("cheap", "summarize"),
        ("frontier", "solve"),
    ]


def test_api_error_is_passed_to_the_next_model():
    models = (
        _model("frontier", 0.0),
        _model("budget", 0.0, mock_error=True),
        _model("cheap", 1.0),
    )
    record = run_one(_exact(), 0, _config_models(models), True)
    assert record.passing_model == "cheap"
    assert record.caught_silent is False
    assert error_section(_solve_prompt("cheap")) == "transport down"
    assert _solve_attempt_error(record, "budget") == "transport down"


def test_json_parse_error_is_passed_without_the_expected_value():
    task = TaskSpec(
        id="addr",
        title="addr",
        prompt="Reply with JSON only.\n",
        verifier="json",
        expected={"secret": "424242"},
    )
    record = run_one(task, 0, _config((0.0, 1.0, 0.0)), True)
    section = error_section(_solve_prompt("cheap"))
    assert section == _solve_attempt_error(record, "budget")
    assert section.startswith("json error:")
    assert "424242" not in section


def test_token_sums_bill_each_tier_including_summaries():
    record = run_one(_exact(), 0, _config((0.0, 0.0, 0.0)), True)
    assert record.input_tokens == sum(estimated_input_tokens(row["prompt"]) for row in CAPTURED)
    assert record.output_tokens == sum(estimated_output_tokens(row["text"]) for row in CAPTURED)
    assert record.token_cost_usd == _priced(CAPTURED)


def test_experiment_logs_one_row_per_trial(tmp_path):
    tasks = (_exact(), _exact_other())
    records = run_experiment(tasks, _config((1.0, 0.0, 0.0), runs=2), tmp_path / "runs.jsonl", True)
    assert len(records) == 4
    loaded = read_jsonl(tmp_path / "runs.jsonl")
    assert len(loaded) == 4
    assert loaded[0].attempts[0].kind == "solve"
    assert loaded[0].passing_model == "budget"


def _exact() -> TaskSpec:
    return TaskSpec(
        id="invoice",
        title="invoice",
        prompt="Reply with the number only.\n",
        verifier="exact",
        expected="455.14",
    )


def _exact_other() -> TaskSpec:
    return TaskSpec(id="other", title="other", prompt="Reply with the code only.\n", verifier="exact", expected="P1")


def _model(key: str, rate: float, mock_error: bool = False) -> ModelConfig:
    input_price, output_price = PRICES[key]
    return ModelConfig(
        key=key,
        model_id=f"mock-{key}",
        provider="gemini",
        input_price_per_million=input_price,
        output_price_per_million=output_price,
        mock_success_rate=rate,
        mock_error=mock_error,
    )


def _config(rates: tuple[float, float, float], runs: int = 1) -> ExperimentConfig:
    models = (
        _model("frontier", rates[2]),
        _model("budget", rates[0]),
        _model("cheap", rates[1]),
    )
    return _config_models(models, runs)


def _config_models(models: tuple[ModelConfig, ...], runs: int = 1) -> ExperimentConfig:
    return ExperimentConfig(
        runs_per_task=runs,
        temperature=0.3,
        summary_max_output_tokens=64,
        output_dir="out",
        tasks_path="tasks.yaml",
        baseline_log="missing.jsonl",
        tier_order=("budget", "cheap", "frontier"),
        models=models,
    )


def _solve_prompt(model_key: str) -> str:
    matches = [row for row in CAPTURED if row["model"] == model_key and row["kind"] == "solve"]
    assert len(matches) == 1
    return matches[0]["prompt"]


def _solve_attempt_error(record, model_key: str) -> str:
    matches = [item for item in record.attempts if item.tier_key == model_key and item.kind == "solve"]
    assert len(matches) == 1
    assert matches[0].error
    return matches[0].error


def _priced(calls: list[dict]) -> float:
    total = 0.0
    for call in calls:
        pin, pout = PRICES[call["model"]]
        total += token_cost_usd(
            estimated_input_tokens(call["prompt"]),
            estimated_output_tokens(call["text"]),
            pin,
            pout,
        )
    return total
