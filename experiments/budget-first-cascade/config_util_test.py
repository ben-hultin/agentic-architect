from pathlib import Path

from config_util import load_config, models_in_order


def test_config_orders_budget_then_cheap_then_frontier():
    config = load_config(Path(__file__).resolve().parent / "config.yaml")
    assert config.runs_per_task == 3
    assert config.summary_max_output_tokens == 256
    assert config.tier_order == ("budget", "cheap", "frontier")
    assert config.tasks_path.endswith("task_set_hard_2.yaml")
    keys = tuple(model.key for model in models_in_order(config))
    assert keys == ("budget", "cheap", "frontier")
    assert config.models[0].input_price_per_million == 0.20
    assert config.models[2].output_price_per_million == 7.50
