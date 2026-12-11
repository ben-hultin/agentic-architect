def limit_kwargs(config, call_kind: str) -> dict[str, int | str | None]:
    if call_kind == "summarize":
        # Budget 0 keeps the 700-token cap for the summary text.
        return {
            "max_output_tokens": config.summary_max_tokens,
            "thinking_level": config.thinking_level,
            "thinking_budget": 0,
        }
    return {
        "max_output_tokens": config.worker_max_output_tokens,
        "thinking_level": config.thinking_level,
        "thinking_budget": None,
    }
