def limit_kwargs(config, call_kind: str) -> dict[str, int | str]:
    if call_kind == "summarize":
        cap = config.summary_max_tokens
    else:
        cap = config.worker_max_output_tokens
    return {"max_output_tokens": cap, "thinking_level": config.thinking_level}
