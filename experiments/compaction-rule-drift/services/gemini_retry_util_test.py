from models import CompletionResult

from services.gemini_retry_util import (
    backoff_delay_s,
    classify_exception,
    failure_of_result,
    is_retryable,
    run_with_retry,
    strip_secrets,
)
from services.gemini_service import gemini_chat_complete


class _StatusError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = code


class _ResponseError(Exception):
    def __init__(self) -> None:
        super().__init__("slow down")
        self.response = type("Response", (), {"status_code": 429})()


class _Usage:
    prompt_token_count = 12
    candidates_token_count = 3
    thoughts_token_count = 1


class _Reply:
    def __init__(self, text: str, tokens: int = 12) -> None:
        self.text = text
        usage = _Usage()
        usage.prompt_token_count = tokens
        self.usage_metadata = usage


def test_backoff_is_capped():
    assert backoff_delay_s(0, 0.5, 8) == 0.5
    assert backoff_delay_s(1, 0.5, 8) == 1.0
    assert backoff_delay_s(2, 0.5, 8) == 2.0
    assert backoff_delay_s(8, 0.5, 8) == 8
    assert is_retryable("timeout") is True
    assert is_retryable("schema_error") is False
    assert strip_secrets("key AIzaSyDUMMYDUMMYDUMMYDUMMY12 sk-live-abcdef12") == (
        "key [redacted] [redacted]"
    )
    assert strip_secrets("mail contractor@vendor.io") == "mail [redacted]"


def test_classify_transient_and_schema():
    assert classify_exception(_StatusError(503, "unavailable")) == "server_error"
    assert classify_exception(_StatusError(500, "internal error")) == "server_error"
    assert classify_exception(_StatusError(401, "denied")) == "auth_error"
    assert classify_exception(_StatusError(400, "bad request")) == "400: bad request"
    assert classify_exception(_StatusError(400, "deadline exceeded")) == "400: deadline exceeded"
    assert classify_exception(_StatusError(400, "user contractor@vendor.io")) == (
        "400: user [redacted]"
    )
    assert classify_exception(_StatusError(400, "malformed function response")) == "schema_error"
    assert classify_exception(_StatusError(503, "malformed schema")) == "server_error"
    assert classify_exception(_StatusError(504, "UNAVAILABLE")) == "timeout"
    assert classify_exception(TimeoutError("deadline exceeded")) == "timeout"
    assert classify_exception(_ResponseError()) == "rate_limited"
    assert classify_exception(RuntimeError("mystery")) == "mystery"
    assert classify_exception(_StatusError(502, "bad gateway")) == "502: bad gateway"
    assert classify_exception(RuntimeError("filler 15000 tokens")) == "filler 15000 tokens"
    assert classify_exception(RuntimeError("http 503")) == "server_error"
    assert failure_of_result(CompletionResult("ok", 4, 1, 0)) is None
    assert failure_of_result(CompletionResult("", 0, 0, 0)) == "empty_response"
    assert failure_of_result(CompletionResult("", 3, 0, 0, error="timeout")) == "timeout"
    assert failure_of_result(CompletionResult("", 3, 0, 0, error="400: bad request")) == (
        "400: bad request"
    )
    assert failure_of_result(CompletionResult("", 3, 0, 0, error="400: deadline exceeded")) == (
        "400: deadline exceeded"
    )
    long_body = "x" * 400
    classified = classify_exception(_StatusError(400, long_body))
    assert classified.startswith("400: ")
    assert len(classified) == len("400: ") + 300


def test_retries_rate_limit_then_succeeds():
    sleeps: list[float] = []
    calls = {"n": 0}

    def flaky() -> CompletionResult:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _StatusError(429, "rate limit")
        return CompletionResult("ok", 8, 2, 0)

    result = run_with_retry(
        flaky, max_retries=3, base_s=0.5, max_s=8, sleep=sleeps.append,
    )
    assert result.error is None and result.text == "ok"
    assert sleeps == [0.5, 1.0]


def test_empty_retry_sums_attempt_tokens():
    blanks = {"n": 0}

    def empty_then_text() -> CompletionResult:
        blanks["n"] += 1
        if blanks["n"] == 1:
            return CompletionResult("", 10, 2, 0)
        return CompletionResult("done", 5, 1, 0)

    slept: list[float] = []
    filled = run_with_retry(
        empty_then_text, max_retries=3, base_s=0.5, max_s=8, sleep=slept.append,
    )
    assert filled.text == "done"
    assert filled.input_tokens == 15 and filled.output_tokens == 3
    assert slept == [0.5]


def test_gateway_and_schema_stop_immediately():
    gateway = {"n": 0}

    def bad_gateway() -> CompletionResult:
        gateway["n"] += 1
        raise _StatusError(502, "bad gateway")

    once = run_with_retry(bad_gateway, max_retries=3, base_s=0.5, max_s=8, sleep=lambda _s: None)
    assert gateway["n"] == 1 and once.error == "502: bad gateway"
    assert is_retryable(once.error) is False
    schema_calls = {"n": 0}

    def rejected() -> CompletionResult:
        schema_calls["n"] += 1
        raise _StatusError(400, "malformed function response")

    denied = run_with_retry(rejected, max_retries=3, base_s=0.5, max_s=8, sleep=lambda _s: None)
    assert schema_calls["n"] == 1 and denied.error == "schema_error"


def test_deadline_status_retries_and_zero_token_winner_keeps_spend():
    calls = {"n": 0}

    def deadline() -> CompletionResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _StatusError(504, "DEADLINE_EXCEEDED")
        return CompletionResult("ok", 4, 1, 0)

    recovered = run_with_retry(deadline, max_retries=2, base_s=0.5, max_s=8, sleep=lambda _s: None)
    assert calls["n"] == 2 and recovered.text == "ok"
    steps = {"n": 0}

    def hidden_zero() -> CompletionResult:
        steps["n"] += 1
        if steps["n"] == 1:
            return CompletionResult("", 9, 1, 0)
        return CompletionResult("ok", 0, 2, 0)

    billed = run_with_retry(hidden_zero, max_retries=2, base_s=0.5, max_s=8, sleep=lambda _s: None)
    assert billed.error == "zero_input_tokens" and billed.input_tokens == 9


def test_exhausted_timeout_keeps_short_reason():
    def always() -> CompletionResult:
        raise TimeoutError("timed out")

    result = run_with_retry(always, max_retries=2, base_s=0.5, max_s=8, sleep=lambda _s: None)
    assert result.error == "timeout"
    assert result.input_tokens == 0


def test_gemini_chat_complete_retries_empty_body():
    calls = {"n": 0}

    def generate(model: str, contents: str, config: object):
        del model, contents, config
        calls["n"] += 1
        if calls["n"] == 1:
            return _Reply("", tokens=0)
        return _Reply("hello", tokens=9)

    result = gemini_chat_complete(
        model_id="gemini-4-hydrogen",
        prompt="go",
        api_key="test-key",
        temperature=0.0,
        timeout_s=1,
        generate_content=generate,
        max_output_tokens=128,
        thinking_level="low",
        max_retries=3,
        backoff_base_s=0.5,
        backoff_max_s=8,
        sleep=lambda _s: None,
    )
    assert calls["n"] == 2
    assert result.text == "hello"
    assert result.input_tokens == 9
    assert result.error is None
