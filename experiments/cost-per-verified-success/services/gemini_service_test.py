from types import SimpleNamespace

from services.gemini_service import gemini_chat_complete


def test_gemini_chat_complete_reads_usage_and_content():
    def fake_generate(model, contents, config):
        assert model == "gemini-3.5-flash-lite"
        assert contents == "Extract the total"
        assert config.temperature == 0.3
        assert config.automatic_function_calling.disable is True
        return SimpleNamespace(
            text="184.37",
            usage_metadata=SimpleNamespace(
                prompt_token_count=11,
                candidates_token_count=3,
            ),
        )

    result = gemini_chat_complete(
        model_id="gemini-3.5-flash-lite",
        prompt="Extract the total",
        api_key="test-key",
        temperature=0.3,
        timeout_s=10,
        generate_content=fake_generate,
    )
    assert result.text == "184.37"
    assert result.input_tokens == 11
    assert result.output_tokens == 3
    assert result.error is None


def test_gemini_chat_complete_surfaces_errors():
    def fake_generate(model, contents, config):
        raise RuntimeError("rate limited")

    result = gemini_chat_complete(
        model_id="gemini-3.5-flash-lite",
        prompt="x",
        api_key="k",
        temperature=0.3,
        timeout_s=10,
        generate_content=fake_generate,
    )
    assert result.error == "rate limited"
    assert result.text == ""