from services.openai_service import openai_chat_complete


def test_openai_chat_complete_reads_usage_and_content():
    def fake_post(url, headers, payload, timeout_s):
        assert url.endswith("/v1/chat/completions")
        assert headers["Authorization"] == "Bearer test-key"
        assert "test-key" not in str(payload)
        return {
            "choices": [{"message": {"content": "184.37"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        }

    result = openai_chat_complete(
        model_id="gpt-4o-mini",
        prompt="Extract the total",
        api_key="test-key",
        temperature=0.3,
        timeout_s=10,
        post_json=fake_post,
    )
    assert result.text == "184.37"
    assert result.input_tokens == 11
    assert result.output_tokens == 3
    assert result.error is None


def test_openai_chat_complete_surfaces_http_errors():
    def fake_post(url, headers, payload, timeout_s):
        raise RuntimeError("HTTP 429")

    result = openai_chat_complete(
        model_id="gpt-4o-mini",
        prompt="x",
        api_key="k",
        temperature=0.3,
        timeout_s=10,
        post_json=fake_post,
    )
    assert result.error == "HTTP 429"
    assert result.text == ""
