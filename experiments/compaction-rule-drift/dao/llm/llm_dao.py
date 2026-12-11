import time
from typing import Any

from models import CompletionResult, ModelConfig
from services.gemini_service import gemini_chat_complete, resolve_gemini_api_key
from services.mock_llm_service import mock_complete

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
DEFAULT_TIMEOUT_S = 60.0
_MISSING_KEY_MSG = (
    f"{GEMINI_API_KEY_ENV} or {GOOGLE_API_KEY_ENV} is not set. "
    "Set one in .env (see .env.example) or the process environment; do not commit keys."
)


def complete_prompt(
    prompt: str,
    model: ModelConfig,
    *,
    dry_run: bool,
    task_id: str,
    trial_index: int,
    attempt: int,
    temperature: float = 0.3,
    call_kind: str = "worker",
    meta: dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    thinking_level: str = "low",
    thinking_budget: int | None = None,
) -> CompletionResult:
    if dry_run or model.provider == "mock":
        return mock_complete(
            prompt=prompt,
            model=model,
            task_id=task_id,
            trial_index=trial_index,
            attempt=attempt,
            call_kind=call_kind,
            meta=meta or {},
            max_output_tokens=max_output_tokens,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
        )
    return _live_gemini(
        prompt, model, temperature, max_output_tokens, thinking_level, thinking_budget,
    )


def _live_gemini(
    prompt: str,
    model: ModelConfig,
    temperature: float,
    max_output_tokens: int | None,
    thinking_level: str,
    thinking_budget: int | None,
) -> CompletionResult:
    if model.provider != "gemini":
        raise ValueError(f"unsupported provider: {model.provider}")
    api_key = resolve_gemini_api_key()
    if not api_key:
        raise RuntimeError(_MISSING_KEY_MSG)
    started = time.monotonic()
    result = gemini_chat_complete(
        model_id=model.model_id,
        prompt=prompt,
        api_key=api_key,
        temperature=temperature,
        timeout_s=DEFAULT_TIMEOUT_S,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        thinking_budget=thinking_budget,
    )
    latency_ms = int((time.monotonic() - started) * 1000)
    return CompletionResult(
        text=result.text,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=latency_ms,
        error=result.error,
    )
