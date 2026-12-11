from services.gemini_service_util import content_config_fields


def test_summary_cap_is_optional_on_content_config():
    bare = content_config_fields(0.0)
    capped = content_config_fields(0.0, 700)
    assert "max_output_tokens" not in bare
    assert capped["max_output_tokens"] == 700
    assert capped["temperature"] == 0.0
