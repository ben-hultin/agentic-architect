import runner_util
from models import ExperimentConfig, ModelConfig, TaskSpec
from log_util import read_jsonl
from runner_util import SIMULATED_FIX_BASE_MINUTES, run_experiment, simulated_fix_minutes


def _task(task_id: str, expected: str) -> TaskSpec:
    return TaskSpec(
        id=task_id,
        title=task_id,
        prompt=f"Return {expected}",
        verifier="exact",
        expected=expected,
    )


def _model(key: str, mock_success_rate: float) -> ModelConfig:
    return ModelConfig(
        key=key,
        model_id=f"mock-{key}",
        provider="mock",
        input_price_per_million=1.0,
        output_price_per_million=2.0,
        mock_success_rate=mock_success_rate,
    )


def test_dry_run_writes_one_row_per_task_model_trial(tmp_path):
    out = tmp_path / "runs.jsonl"
    experiment = ExperimentConfig(
        runs_per_task=3,
        max_retries=1,
        temperature=0.3,
        human_hourly_rate_usd=80.0,
        sensitivity_rates_usd=(50.0, 80.0, 150.0),
        output_dir=str(tmp_path),
        models=(
            _model("cheap", 0.4),
            _model("frontier", 0.8),
        ),
    )
    tasks = (_task("alpha", "A"), _task("beta", "B"))
    records = run_experiment(
        tasks=tasks,
        config=experiment,
        log_path=out,
        dry_run=True,
        simulate_human_time=False,
    )
    assert len(records) == 2 * 2 * 3
    assert all(row.human_fix_minutes == 0.0 for row in records)
    loaded = read_jsonl(out)
    assert len(loaded) == 12
    assert {row.model_key for row in loaded} == {"cheap", "frontier"}


def test_retries_accumulate_tokens_on_one_run(tmp_path):
    experiment = ExperimentConfig(
        runs_per_task=1,
        max_retries=2,
        temperature=0.3,
        human_hourly_rate_usd=80.0,
        sensitivity_rates_usd=(80.0,),
        output_dir=str(tmp_path),
        models=(_model("cheap", 0.0),),
    )
    records = run_experiment(
        tasks=(_task("alpha", "A"),),
        config=experiment,
        log_path=tmp_path / "runs.jsonl",
        dry_run=True,
        simulate_human_time=False,
    )
    assert len(records) == 1
    row = records[0]
    assert row.verified is False
    assert row.retries == 2
    assert row.input_tokens > 0
    assert row.output_tokens > 0
    assert row.token_cost_usd > 0


def test_run_experiment_writes_each_record_before_the_next(tmp_path, monkeypatch):
    log_path = tmp_path / "runs.jsonl"
    seen_on_disk = []
    original = runner_util.run_one

    def spy(*args, **kwargs):
        seen_on_disk.append(len(read_jsonl(log_path)))
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_util, "run_one", spy)
    experiment = ExperimentConfig(
        runs_per_task=3,
        max_retries=0,
        temperature=0.3,
        human_hourly_rate_usd=80.0,
        sensitivity_rates_usd=(80.0,),
        output_dir=str(tmp_path),
        models=(_model("cheap", 1.0),),
    )
    records = run_experiment(
        tasks=(_task("alpha", "A"),),
        config=experiment,
        log_path=log_path,
        dry_run=True,
        simulate_human_time=False,
    )
    assert seen_on_disk == [0, 1, 2]
    assert len(records) == 3
    assert len(read_jsonl(log_path)) == 3


def test_partial_log_survives_mid_run_failure(tmp_path, monkeypatch):
    log_path = tmp_path / "runs.jsonl"
    calls = {"n": 0}
    original = runner_util.run_one

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_util, "run_one", flaky)
    experiment = ExperimentConfig(
        runs_per_task=3,
        max_retries=0,
        temperature=0.3,
        human_hourly_rate_usd=80.0,
        sensitivity_rates_usd=(80.0,),
        output_dir=str(tmp_path),
        models=(_model("cheap", 1.0),),
    )
    try:
        run_experiment(
            tasks=(_task("alpha", "A"),),
            config=experiment,
            log_path=log_path,
            dry_run=True,
            simulate_human_time=False,
        )
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    surviving = read_jsonl(log_path)
    assert len(surviving) == 1
    assert surviving[0].task_id == "alpha"


def test_simulate_human_time_only_fills_failures():
    assert simulated_fix_minutes("cheap", "t", 0, verified=True) == 0.0
    failed = simulated_fix_minutes("cheap", "t", 0, verified=False)
    assert failed > 0
    assert simulated_fix_minutes("cheap", "t", 0, verified=False) == failed
    assert (
        SIMULATED_FIX_BASE_MINUTES["budget"]
        > SIMULATED_FIX_BASE_MINUTES["cheap"]
        > SIMULATED_FIX_BASE_MINUTES["frontier"]
    )


def test_full_task_set_dry_run_writes_one_hundred_runs(tmp_path):
    from config_util import load_config
    from pathlib import Path
    from tasks_util import load_tasks

    root = Path(__file__).resolve().parent
    config = load_config(root / "config.yaml")
    tasks = load_tasks(root / "tasks" / "task_set.yaml")
    records = run_experiment(
        tasks=tasks,
        config=config,
        log_path=tmp_path / "runs.jsonl",
        dry_run=True,
        simulate_human_time=True,
    )
    expected = len(tasks) * len(config.models) * config.runs_per_task
    assert expected == 150
    assert len(records) == 150
    assert any(row.human_fix_minutes > 0 for row in records)
    assert any(row.verified for row in records)
