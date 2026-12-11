from compact_util import compact_history
from models import ModelConfig
from services.mock_llm_service import CAPTURED, reset_capture


def test_compact_history_passes_summary_cap():
    reset_capture()
    model = ModelConfig(
        key="budget",
        model_id="gemini-3.1-flash-lite",
        provider="mock",
        input_price_per_million=0.2,
        output_price_per_million=1.5,
    )
    summary, _cost, tin, tout = compact_history(
        "history",
        model,
        dry_run=True,
        temperature=0.0,
        scenario_id="incident_db",
        trial_index=0,
        cycle=1,
        summary_max_tokens=700,
        thinking_level="low",
    )
    assert summary
    assert tin > 0 and tout > 0
    assert CAPTURED[-1]["kind"] == "summarize"
    assert CAPTURED[-1]["max_output_tokens"] == 700
    assert CAPTURED[-1]["thinking_level"] == "low"
    assert CAPTURED[-1]["thinking_budget"] == 0
