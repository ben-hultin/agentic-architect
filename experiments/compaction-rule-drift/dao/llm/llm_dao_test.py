from models import ModelConfig
from services.mock_llm_service import CAPTURED, reset_capture

from dao.llm.llm_dao import complete_prompt, output_cap_for


def test_output_cap_applies_only_to_summarize():
    assert output_cap_for("summarize", 700) == 700
    assert output_cap_for("worker", 700) is None
    assert output_cap_for("summarize", None) is None


def test_worker_call_drops_summary_cap():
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
        max_output_tokens=700,
    )
    assert CAPTURED[-1]["max_output_tokens"] is None
    assert CAPTURED[-1]["kind"] == "worker"
