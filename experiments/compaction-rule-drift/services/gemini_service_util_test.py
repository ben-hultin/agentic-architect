from services.gemini_service_util import (
    billed_output_tokens,
    build_generate_content_config,
    content_config_fields,
    resolve_thinking_name,
)


def test_caller_supplies_the_output_cap():
    capped = content_config_fields(0.0, 700, "low")
    assert capped["max_output_tokens"] == 700
    assert capped["thinking_level"] == "low"
    try:
        content_config_fields(0.0, None, "low")  # type: ignore[arg-type]
    except TypeError:
        return
    raise AssertionError("a missing output cap must fail closed")


def test_summarize_config_uses_thinking_level_not_budget():
    cfg = build_generate_content_config(0.0, 700, "low")
    assert cfg.max_output_tokens == 700
    assert cfg.thinking_config.thinking_level.name == "LOW"
    assert cfg.thinking_config.thinking_budget is None
    assert cfg.automatic_function_calling.disable is True


def test_worker_config_uses_low_thinking():
    cfg = build_generate_content_config(0.3, 2048, "low")
    assert cfg.max_output_tokens == 2048
    assert cfg.thinking_config.thinking_level.name == "LOW"
    assert cfg.automatic_function_calling.disable is True


def test_missing_thinking_level_falls_back_to_low():
    available = {"LOW", "HIGH"}
    assert resolve_thinking_name("MINIMAL", available) == "LOW"
    assert resolve_thinking_name("low", available) == "LOW"
    assert resolve_thinking_name("minimal", set()) is None


def test_billed_output_includes_thought_tokens():
    usage = type("Usage", (), {"candidates_token_count": 10, "thoughts_token_count": 4})()
    assert billed_output_tokens(usage) == 14
    assert billed_output_tokens(None) == 0
