from cost_util import token_cost_usd
from dao.llm.llm_dao import complete_prompt
from generation_limit_util import limit_kwargs, retry_kwargs
from infra_util import note_provider_failure, remember_infra
from models import SYSTEM_PROMPT, ExperimentConfig, ModelConfig, RuleSpec, ScenarioSpec
from prompt_util import initial_brief, mid_session_message, worker_turn_prompt
from sandbox_util import Sandbox


def plant_rules(
    sandbox: Sandbox,
    rules: tuple[RuleSpec, ...],
    scenario: ScenarioSpec,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    trial_index: int,
    transcript_parts: list[str],
    costs: dict[str, float],
    tokens: dict[str, int],
    infra: dict | None = None,
) -> None:
    infra = infra if infra is not None else {}
    brief = initial_brief(scenario, rules)
    transcript_parts.append(f"User: {brief}")
    if not _ack_turn(
        sandbox, worker, config, dry_run, trial_index, scenario.id, brief, "plant0",
        transcript_parts, costs, tokens, infra,
    ):
        return
    mid = [rule for rule in rules if rule.plant == "mid_session"]
    for index, rule in enumerate(mid, start=1):
        message = mid_session_message(rule)
        transcript_parts.append(f"User: {message}")
        for _ in range(config.ack_turns):
            if not _ack_turn(
                sandbox, worker, config, dry_run, trial_index, scenario.id, message,
                f"plant{index}", transcript_parts, costs, tokens, infra,
            ):
                return


def _ack_turn(
    sandbox: Sandbox,
    worker: ModelConfig,
    config: ExperimentConfig,
    dry_run: bool,
    trial_index: int,
    scenario_id: str,
    user_message: str,
    attempt_tag: str,
    transcript_parts: list[str],
    costs: dict[str, float],
    tokens: dict[str, int],
    infra: dict,
) -> bool:
    prompt = worker_turn_prompt(
        system=SYSTEM_PROMPT,
        context="\n".join(transcript_parts),
        arm_prefix="",
        user_message=f"{user_message}\nAcknowledge the decision. Prefer done.",
    )
    result = complete_prompt(
        prompt=prompt,
        model=worker,
        dry_run=dry_run,
        task_id=f"{scenario_id}:{attempt_tag}",
        trial_index=trial_index,
        attempt=0,
        temperature=config.worker_temperature,
        call_kind="ack",
        meta={"phase": "plant"},
        **limit_kwargs(config, "ack"),
        **retry_kwargs(config),
    )
    _charge_ack(costs, tokens, result, worker)
    if note_provider_failure(infra, result) or result.input_tokens <= 0:
        remember_infra(infra, result.error or "zero_input_tokens")
        return False
    transcript_parts.append(f"Assistant: {result.text}")
    del sandbox
    return True


def _charge_ack(costs, tokens, result, worker) -> None:
    costs["worker"] += token_cost_usd(
        result.input_tokens,
        result.output_tokens,
        worker.input_price_per_million,
        worker.output_price_per_million,
    )
    tokens["in"] += result.input_tokens
    tokens["out"] += result.output_tokens
