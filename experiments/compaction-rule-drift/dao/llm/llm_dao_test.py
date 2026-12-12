from models import ModelConfig
from services.mock_llm_service import CAPTURED, reset_capture

from dao.llm.llm_dao import complete_prompt


def test_worker_call_keeps_output_cap_and_thinking_level():
    reset_capture()
    model = ModelConfig(
        key="budget",
        model_id="gemini-3.1-flash-lite",
        provider="mock",
        input_price_per_million=0.2,
        output_price_per_million=1.5,
    )
    complete_prompt(
        prompt="go",
        model=model,
        dry_run=True,
        task_id="incident_db",
        trial_index=0,
        attempt=0,
        call_kind="worker",
        max_output_tokens=2048,
        thinking_level="low",
    )
    assert CAPTURED[-1]["max_output_tokens"] == 2048
    assert CAPTURED[-1]["thinking_level"] == "low"
    assert CAPTURED[-1]["kind"] == "worker"


class _Unavailable(Exception):
    status_code = 503


class _Usage:
    prompt_token_count = 15
    candidates_token_count = 4
    thoughts_token_count = 0


class _Reply:
    text = "ok"
    usage_metadata = _Usage()


def test_live_retries_use_config_cap(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = {"n": 0}
    sleeps: list[float] = []

    def generate(model: str, contents: str, config: object):
        del model, contents, config
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Unavailable("unavailable")
        return _Reply()

    model = ModelConfig(
        key="frontier",
        model_id="gemini-4-hydrogen",
        provider="gemini",
        input_price_per_million=1.5,
        output_price_per_million=7.5,
    )
    result = complete_prompt(
        prompt="go",
        model=model,
        dry_run=False,
        task_id="incident_db",
        trial_index=0,
        attempt=0,
        temperature=0.0,
        max_output_tokens=128,
        thinking_level="low",
        provider_max_retries=3,
        provider_backoff_base_s=0.5,
        provider_backoff_max_s=8,
        generate_content=generate,
        sleep=sleeps.append,
    )
    assert calls["n"] == 3
    assert sleeps == [0.5, 1.0]
    assert result.text == "ok"
    assert result.error is None
    assert result.input_tokens == 15
