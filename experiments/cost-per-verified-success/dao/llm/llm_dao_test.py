import pytest

from dao.llm.llm_dao import complete_prompt
from models import ModelConfig


CHEAP = ModelConfig(
    key="cheap",
    model_id="gpt-4o-mini",
    provider="openai",
    input_price_per_million=0.15,
    output_price_per_million=0.60,
    mock_success_rate=1.0,
)


def test_dry_run_does_not_require_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = complete_prompt(
        prompt="Return 1",
        model=CHEAP,
        dry_run=True,
        task_id="t",
        trial_index=0,
        attempt=0,
        golden_text="1",
    )
    assert result.error is None
    assert result.text
    assert result.input_tokens > 0


def test_live_openai_without_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        complete_prompt(
            prompt="Return 1",
            model=CHEAP,
            dry_run=False,
            task_id="t",
            trial_index=0,
            attempt=0,
            golden_text="1",
        )


def test_dry_run_is_deterministic_for_same_seed():
    first = complete_prompt(
        prompt="p",
        model=CHEAP,
        dry_run=True,
        task_id="same",
        trial_index=1,
        attempt=0,
        golden_text="GOLD",
    )
    second = complete_prompt(
        prompt="p",
        model=CHEAP,
        dry_run=True,
        task_id="same",
        trial_index=1,
        attempt=0,
        golden_text="GOLD",
    )
    assert first.text == second.text
    assert first.input_tokens == second.input_tokens
