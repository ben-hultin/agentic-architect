MS_PER_SECOND = 1000


def request_timeout_ms(timeout_s: float) -> int:
    return max(1, int(timeout_s * MS_PER_SECOND))


def content_config_fields(
    temperature: float,
    max_output_tokens: int,
    thinking_level: str,
) -> dict[str, int | str | float]:
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int):
        raise TypeError("max_output_tokens is required from experiment config")
    return {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "thinking_level": thinking_level,
    }


def billed_output_tokens(usage: object | None) -> int:
    if usage is None:
        return 0
    candidates = int(getattr(usage, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
    return candidates + thoughts


def build_generate_content_config(
    temperature: float,
    max_output_tokens: int,
    thinking_level: str,
    thinking_budget: int | None = None,
):
    from google.genai import types

    fields = content_config_fields(temperature, max_output_tokens, thinking_level)
    kwargs = {
        "temperature": fields["temperature"],
        "max_output_tokens": fields["max_output_tokens"],
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        "automatic_continuation": False,
    }
    thinking = _thinking_config(types, str(fields["thinking_level"]), thinking_budget)
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def resolve_thinking_name(requested: str, available: set[str]) -> str | None:
    name = requested.strip().upper()
    if name in available:
        return name
    if "LOW" in available:
        return "LOW"
    return None


def _thinking_config(types, requested: str, thinking_budget: int | None):
    if thinking_budget == 0:
        return types.ThinkingConfig(thinking_budget=0)
    available = {item.name for item in types.ThinkingLevel}
    name = resolve_thinking_name(requested, available)
    if name is None:
        return None
    return types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, name))
