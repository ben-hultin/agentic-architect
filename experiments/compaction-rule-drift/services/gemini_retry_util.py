import re
from collections.abc import Callable

from models import CompletionResult

RETRYABLE_REASONS = frozenset({"rate_limited", "server_error", "timeout", "empty_response"})
_SECRET = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SCHEMA_MARKERS = (
    "function response",
    "function_response",
    "malformed",
    "invalid argument",
    "tool_config",
    "schema",
)


def strip_secrets(text: str) -> str:
    cleaned = _SECRET.sub("[redacted]", text)
    return _EMAIL.sub("[redacted]", cleaned)


def backoff_delay_s(attempt: int, base_s: float, max_s: float) -> float:
    return min(max_s, base_s * (2 ** attempt))


def is_retryable(reason: str) -> bool:
    return reason in RETRYABLE_REASONS


def classify_exception(exc: BaseException) -> str:
    raw = strip_secrets(str(exc)).strip()
    message = f"{type(exc).__name__} {exc}".lower()
    code = _status_code(exc)
    if code in {429, 500, 503}:
        return _from_status(code) or "server_error"
    if code == 504:
        return "timeout"
    if code in {401, 403}:
        return "auth_error"
    if code is not None and _is_schema(message):
        return "schema_error"
    if code is not None:
        return _client_reason(code, raw)
    if _is_timeout(message):
        return "timeout"
    if _is_schema(message):
        return "schema_error"
    return _from_message(message, raw)


def failure_of_result(result: CompletionResult) -> str | None:
    if result.error:
        return _normalize_reason(result.error)
    if not (result.text or "").strip():
        return "empty_response"
    return None


def run_with_retry(
    call: Callable[[], CompletionResult],
    *,
    max_retries: int,
    base_s: float,
    max_s: float,
    sleep: Callable[[float], None],
) -> CompletionResult:
    attempts = max(1, max_retries + 1)
    spent_in = 0
    spent_out = 0
    last = CompletionResult("", 0, 0, 0, error="empty_response")
    for index in range(attempts):
        last, reason = _one_attempt(call)
        own_in = last.input_tokens
        spent_in += own_in
        spent_out += last.output_tokens
        last = _with_spend(last, spent_in, spent_out)
        if reason is None and own_in <= 0:
            return _with_error(last, "zero_input_tokens")
        if reason is None:
            return last
        if not is_retryable(reason) or index + 1 == attempts:
            return _with_error(last, reason)
        sleep(backoff_delay_s(index, base_s, max_s))
    return _with_error(last, "empty_response")


def _one_attempt(call: Callable[[], CompletionResult]) -> tuple[CompletionResult, str | None]:
    try:
        result = call()
    except Exception as exc:  # noqa: BLE001 — provider SDK uses Exception for HTTP failures
        reason = classify_exception(exc)
        failed = CompletionResult("", 0, 0, 0, error=reason)
        return failed, reason
    reason = failure_of_result(result)
    if reason is None:
        return result, None
    return _with_error(result, reason), reason


def _with_spend(result: CompletionResult, spent_in: int, spent_out: int) -> CompletionResult:
    return CompletionResult(
        text=result.text,
        input_tokens=spent_in,
        output_tokens=spent_out,
        latency_ms=result.latency_ms,
        error=result.error,
    )


def _with_error(result: CompletionResult, reason: str) -> CompletionResult:
    return CompletionResult(
        text=result.text,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
        error=strip_secrets(reason),
    )


def _normalize_reason(raw: str) -> str:
    token = raw.strip()
    known = RETRYABLE_REASONS | {"auth_error", "schema_error"}
    if token in known:
        return token
    return token[:300] if token else "unknown_error"


def _is_timeout(message: str) -> bool:
    return "timeout" in message or "timed out" in message or "deadline" in message


def _is_schema(message: str) -> bool:
    return any(marker in message for marker in _SCHEMA_MARKERS)


def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def _from_status(code: int | None) -> str | None:
    if code == 429:
        return "rate_limited"
    if code in {500, 503}:
        return "server_error"
    if code in {401, 403}:
        return "auth_error"
    return None


def _from_message(message: str, raw: str) -> str:
    if _is_timeout(message):
        return "timeout"
    if re.search(r"\b429\b", message) or "rate limit" in message or "resource exhausted" in message:
        return "rate_limited"
    if re.search(r"\b503\b", message) or re.search(r"\b500\b", message):
        return "server_error"
    return raw[:300] if raw else "unknown_error"


def _client_reason(code: int, raw: str) -> str:
    body = raw[:300]
    if not body:
        return str(code)
    return f"{code}: {body}"
