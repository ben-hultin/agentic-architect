MS_PER_SECOND = 1000


def request_timeout_ms(timeout_s: float) -> int:
    return max(1, int(timeout_s * MS_PER_SECOND))


def content_config_fields(
    temperature: float,
    max_output_tokens: int | None = None,
) -> dict[str, int | float]:
    fields: dict[str, int | float] = {"temperature": temperature}
    if max_output_tokens is not None:
        fields["max_output_tokens"] = max_output_tokens
    return fields


def build_generate_content_config(
    temperature: float,
    max_output_tokens: int | None = None,
):
    from google.genai import types

    fields = content_config_fields(temperature, max_output_tokens)
    kwargs = {
        "temperature": fields["temperature"],
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
    }
    if "max_output_tokens" in fields:
        kwargs["max_output_tokens"] = fields["max_output_tokens"]
    return types.GenerateContentConfig(**kwargs)
