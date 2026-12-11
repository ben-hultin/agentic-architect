from config_util import load_config
from generation_limit_util import limit_kwargs
from path_util import EXPERIMENT_ROOT


def test_summarize_and_worker_caps_come_from_config():
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    summary = limit_kwargs(config, "summarize")
    worker = limit_kwargs(config, "worker")
    assert summary == {"max_output_tokens": 700, "thinking_level": "low"}
    assert worker["max_output_tokens"] == 2048
    assert worker["thinking_level"] == "low"
    assert "thinking_budget" not in summary
    assert "thinking_budget" not in worker
    assert config.worker_max_output_tokens == 2048
