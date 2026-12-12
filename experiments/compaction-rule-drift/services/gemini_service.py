import os
import time
from collections.abc import Callable
from typing import Any, Protocol

from models import (
    DEFAULT_PROVIDER_BACKOFF_BASE_S,
    DEFAULT_PROVIDER_BACKOFF_MAX_S,
    DEFAULT_PROVIDER_MAX_RETRIES,
    CompletionResult,
)

from services.gemini_retry_util import run_with_retry
from services.gemini_service_util import (
    billed_output_tokens,
    build_generate_content_config,
    request_timeout_ms,
)

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"


class GenerateContentFn(Protocol):
    def __call__(self, model: str, contents: str, config: Any) -> Any: ...


def resolve_gemini_api_key() -> str | None:
    return os.environ.get(GEMINI_API_KEY_ENV) or os.environ.get(GOOGLE_API_KEY_ENV)


def gemini_chat_complete(
    model_id: str,
    prompt: str,
    api_key: str,
    temperature: float,
    timeout_s: float,
    generate_content: GenerateContentFn | None = None,
    max_output_tokens: int | None = None,
    thinking_level: str = "low",
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
    backoff_base_s: float = DEFAULT_PROVIDER_BACKOFF_BASE_S,
    backoff_max_s: float = DEFAULT_PROVIDER_BACKOFF_MAX_S,
    sleep: Callable[[float], None] | None = None,
) -> CompletionResult:
    def attempt() -> CompletionResult:
        generate = generate_content or _default_generate(api_key, timeout_s)
        config = build_generate_content_config(temperature, max_output_tokens, thinking_level)
        return _from_response(generate(model_id, prompt, config))

    return run_with_retry(
        attempt,
        max_retries=max_retries,
        base_s=backoff_base_s,
        max_s=backoff_max_s,
        sleep=sleep or time.sleep,
    )


def _default_generate(api_key: str, timeout_s: float) -> GenerateContentFn:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=request_timeout_ms(timeout_s)),
    )

    def generate(model: str, contents: str, config: Any) -> Any:
        return client.models.generate_content(model=model, contents=contents, config=config)

    return generate


def _from_response(response: Any) -> CompletionResult:
    text = response.text or ""
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = billed_output_tokens(usage)
    return CompletionResult(
        text=text, input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=0, error=None,
    )
