from services.gemini_service_util import build_generate_content_config, request_timeout_ms


def test_request_timeout_ms_converts_seconds_to_milliseconds():
    assert request_timeout_ms(60.0) == 60_000
    assert request_timeout_ms(0.5) == 500


def test_build_generate_content_config_disables_afc():
    config = build_generate_content_config(0.3)
    assert config.temperature == 0.3
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True