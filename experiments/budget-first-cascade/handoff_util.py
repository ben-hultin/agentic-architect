STEPS_LABEL = "Steps:"
ERROR_LABEL = "Error:"
NO_STEPS = "No steps recorded."


def summary_prompt(task_prompt: str, answer: str, max_output_tokens: int) -> str:
    body = answer.strip() or "(empty)"
    return "\n".join(
        [
            "Summarize the steps you performed to produce the answer below.",
            "Do not solve the task again. Reply with a short step list only.",
            f"Keep the summary under {max_output_tokens} tokens.",
            "",
            "Task:",
            task_prompt.strip(),
            "",
            "Answer:",
            body,
        ]
    )


def retry_prompt(task_prompt: str, steps: str, error: str) -> str:
    cleaned = error.strip()
    if not cleaned:
        raise ValueError("retry prompt requires an error")
    step_text = steps.strip() or NO_STEPS
    return "\n".join(
        [
            task_prompt.strip(),
            "",
            "A previous attempt failed verification. Do not assume its answer is correct.",
            STEPS_LABEL,
            step_text,
            "",
            ERROR_LABEL,
            cleaned,
            "",
            "Reply in the format the task requires.",
        ]
    )


def clip_summary(text: str, max_output_tokens: int) -> str:
    body = text.strip()
    if not body:
        return NO_STEPS
    cap = max(1, max_output_tokens) * 4
    if len(body) <= cap:
        return body
    return body[: cap - 3] + "..."


def error_section(prompt: str) -> str:
    marker = f"\n{ERROR_LABEL}\n"
    index = prompt.rfind(marker)
    if index < 0:
        raise ValueError("prompt has no Error block")
    rest = prompt[index + len(marker) :]
    trailer = "\n\nReply in the format the task requires."
    if rest.endswith(trailer):
        return rest[: -len(trailer)].strip()
    return rest.strip()
