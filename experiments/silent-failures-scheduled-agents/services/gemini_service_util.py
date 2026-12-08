from google.genai import types


def request_timeout_ms(timeout_s: float) -> int:
    return max(1, int(timeout_s * 1000))


def build_generate_content_config(temperature: float) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=temperature,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )