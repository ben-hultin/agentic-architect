def retry_kwargs(config) -> dict[str, int | float]:
    return {
        "provider_max_retries": config.provider_max_retries,
        "provider_backoff_base_s": config.provider_backoff_base_s,
        "provider_backoff_max_s": config.provider_backoff_max_s,
    }


def limit_kwargs(config, call_kind: str) -> dict[str, int | str]:
    if call_kind == "summarize":
        cap = config.summary_max_tokens
    else:
        cap = config.worker_max_output_tokens
    # Gemini 3 and 4 reject thinking_budget. thinking_level is the supported control.
    return {"max_output_tokens": cap, "thinking_level": config.thinking_level}
