from services.gemini_service_util import (
    WORKER_OUTPUT_CAP,
    billed_output_tokens,
    content_config_fields,
)


def test_unset_cap_uses_worker_ceiling_and_minimal_thinking():
    bare = content_config_fields(0.0)
    capped = content_config_fields(0.0, 700, "minimal")
    assert bare["max_output_tokens"] == WORKER_OUTPUT_CAP
    assert bare["thinking_level"] == "minimal"
    assert capped["max_output_tokens"] == 700


def test_billed_output_includes_thought_tokens():
    usage = type("Usage", (), {"candidates_token_count": 10, "thoughts_token_count": 4})()
    assert billed_output_tokens(usage) == 14
    assert billed_output_tokens(None) == 0
