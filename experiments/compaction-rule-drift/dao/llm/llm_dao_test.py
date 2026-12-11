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
        thinking_level="minimal",
    )
    assert CAPTURED[-1]["max_output_tokens"] == 2048
    assert CAPTURED[-1]["thinking_level"] == "minimal"
    assert CAPTURED[-1]["kind"] == "worker"
