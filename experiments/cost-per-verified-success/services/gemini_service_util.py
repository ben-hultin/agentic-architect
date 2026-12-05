MS_PER_SECOND = 1000


def request_timeout_ms(timeout_s: float) -> int:
    """google-genai HttpOptions.timeout is in milliseconds."""
    return max(1, int(timeout_s * MS_PER_SECOND))


def build_generate_content_config(temperature: float):
    from google.genai import types

    return types.GenerateContentConfig(
        temperature=temperature,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )