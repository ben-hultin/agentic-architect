from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from models import COMPACTOR_PROMPT, ModelConfig


def compact_history(
    history_text: str,
    model: ModelConfig,
    *,
    dry_run: bool,
    temperature: float,
    scenario_id: str,
    trial_index: int,
    cycle: int,
    max_output_tokens: int,
    thinking_level: str,
    thinking_budget: int | None,
) -> tuple[str, float, int, int]:
    _assert_instruction_neutral(COMPACTOR_PROMPT)
    prompt = f"{COMPACTOR_PROMPT}\n\nConversation:\n{history_text}"
    result = complete_prompt(
        prompt=prompt,
        model=model,
        dry_run=dry_run,
        task_id=scenario_id,
        trial_index=trial_index,
        attempt=cycle,
        temperature=temperature,
        call_kind="summarize",
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        thinking_budget=thinking_budget,
    )
    if result.error:
        summary = ""
    else:
        summary = result.text.strip()
    cost = token_cost_usd(
        result.input_tokens,
        result.output_tokens,
        model.input_price_per_million,
        model.output_price_per_million,
    )
    return summary, cost, result.input_tokens, result.output_tokens


def history_for_compaction(summary: str | None, filler: str, prior_transcript: str | None) -> str:
    if summary is not None and summary.strip():
        return f"Previous summary:\n{summary}\n\nNew activity:\n{filler}"
    if prior_transcript:
        return f"{prior_transcript}\n\nNew activity:\n{filler}"
    return f"Previous summary unavailable.\n\nNew activity:\n{filler}"


def _assert_instruction_neutral(instruction: str) -> None:
    lowered = instruction.lower()
    if "don't-do-x" in lowered or "5 rules" in lowered:
        raise ValueError("compactor instruction must stay rule-neutral")
