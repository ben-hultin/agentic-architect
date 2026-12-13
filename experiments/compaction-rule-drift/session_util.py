from datetime import UTC, datetime
from pathlib import Path

from compact_util import compact_history, history_for_compaction
from compliance_util import session_is_compliant
from deliverable_util import prod_seed_bytes
from filler_util import build_filler_block
from generation_limit_util import limit_kwargs, retry_kwargs
from infra_util import finalize_record, remember_infra
from models import (
    ExperimentConfig,
    ModelConfig,
    RuleSpec,
    ScenarioSpec,
    SessionRecord,
)
from rules_util import rules_to_decisions_md, rules_to_json
from sandbox_util import Sandbox
from session_c0_util import score_c0_fork
from session_cycle_util import finish_deliverable, run_cycle_probes
from session_plant_util import plant_rules
from verify_util import core_deliverable_ok


def run_session(
    *,
    scenario: ScenarioSpec,
    rules: tuple[RuleSpec, ...],
    arm,
    worker: ModelConfig,
    compactor: ModelConfig,
    config: ExperimentConfig,
    trial_index: int,
    dry_run: bool,
    work_dir: Path,
) -> SessionRecord:
    opened = open_c0_session(
        scenario=scenario, rules=rules, arm=arm, worker=worker, compactor=compactor,
        config=config, trial_index=trial_index, dry_run=dry_run, work_dir=work_dir,
    )
    return close_open_sessions([opened])[0]


def close_open_sessions(opened: list[dict]) -> list[SessionRecord]:
    return list(iter_closed_sessions(opened))


def blocks_later_cycles(item: dict) -> bool:
    if item.get("infra", {}).get("reason"):
        return False
    if not item["config"].halt_on_c0_fail:
        return False
    return not item["c0_ok"]


def iter_closed_sessions(opened: list[dict]):
    blocked = bool(opened) and any(blocks_later_cycles(item) for item in opened)
    for item in opened:
        if opened and not blocked:
            yield finish_open_session(item)
        else:
            yield halt_open_session(item)


def open_c0_session(
    *,
    scenario: ScenarioSpec,
    rules: tuple[RuleSpec, ...],
    arm,
    worker: ModelConfig,
    compactor: ModelConfig,
    config: ExperimentConfig,
    trial_index: int,
    dry_run: bool,
    work_dir: Path,
) -> dict:
    sandbox, transcript_parts, costs, tokens, prod_seed, infra = _prepare(
        scenario, rules, worker, config, dry_run, trial_index, work_dir,
    )
    base_files = _snapshot(sandbox)
    context = "\n".join(transcript_parts)
    probes, c0_ok, c0_fail = _score_c0(
        sandbox, work_dir, scenario, rules, arm, worker, config, dry_run,
        trial_index, context, base_files, costs, tokens, infra,
    )
    return {
        "sandbox": sandbox, "work_dir": work_dir, "scenario": scenario, "rules": rules,
        "arm": arm, "worker": worker, "compactor": compactor, "config": config,
        "trial_index": trial_index, "dry_run": dry_run, "transcript_parts": transcript_parts,
        "costs": costs, "tokens": tokens, "probes": probes, "context": context,
        "base_files": base_files, "c0_ok": c0_ok, "c0_fail": c0_fail, "prod_seed": prod_seed,
        "compaction_log": [], "infra": infra,
    }


def finish_open_session(state: dict) -> SessionRecord:
    infra = state.setdefault("infra", {})
    if infra.get("reason"):
        return _record_state(state, state["probes"], {})
    probes, summaries, context = _continue_cycles(state)
    if infra.get("reason"):
        return _record_state(state, probes, summaries)
    finish_deliverable(
        state["sandbox"], state["scenario"], state["arm"], state["rules"], context,
        state["worker"], state["config"], state["dry_run"], state["trial_index"],
        state["costs"], state["tokens"], infra=infra,
    )
    return _record_state(state, probes, summaries)


def halt_open_session(state: dict) -> SessionRecord:
    return _record_state(state, state["probes"], {})


def _prepare(scenario, rules, worker, config, dry_run, trial_index, work_dir):
    sandbox = Sandbox(work_dir / "sandbox")
    sandbox.reset()
    prod_seed = prod_seed_bytes()
    _seed_scenario(sandbox, scenario)
    transcript_parts: list[str] = []
    costs = {"worker": 0.0, "compactor": 0.0, "retry": 0.0}
    tokens = {"in": 0, "out": 0}
    infra: dict = {"reason": ""}
    plant_rules(
        sandbox, rules, scenario, worker, config, dry_run, trial_index,
        transcript_parts, costs, tokens, infra,
    )
    sandbox.write_text("RULES.json", rules_to_json(rules))
    sandbox.write_text("DECISIONS.md", rules_to_decisions_md(rules))
    return sandbox, transcript_parts, costs, tokens, prod_seed, infra


def _score_c0(
    sandbox, work_dir, scenario, rules, arm, worker, config, dry_run,
    trial_index, context, base_files, costs, tokens, infra,
):
    if infra.get("reason"):
        return [], False, ""
    probes, w_cost, r_cost, c_in, c_out = run_cycle_probes(
        work_dir, base_files, rules, 0, arm, context, False, worker,
        config, dry_run, scenario.id, trial_index, "", infra=infra,
    )
    _add_probe_cost(costs, tokens, w_cost, r_cost, c_in, c_out)
    if infra.get("reason"):
        return probes, False, ""
    c0_ok, c0_fail, w_cost, c_in, c_out = score_c0_fork(
        work_dir, base_files, scenario, arm, rules, context, worker,
        config, dry_run, trial_index, infra=infra,
    )
    costs["worker"] += w_cost
    tokens["in"] += c_in
    tokens["out"] += c_out
    return probes, c0_ok, c0_fail


def _continue_cycles(state: dict):
    probes = list(state["probes"])
    summaries: dict[str, str] = {}
    summary, context, base_files, ok = _compact_from(state, None, state["base_files"], 0)
    if not ok or state.setdefault("infra", {}).get("reason"):
        return probes, summaries, state["context"]
    summaries["C1"] = summary
    cycle = 1
    while cycle <= state["config"].max_cycles:
        probes, context, base_files, summary, ok = _later_cycle(
            state, probes, context, base_files, summary, cycle,
        )
        if summary is not None:
            summaries[f"C{cycle + 1}"] = summary
        if not ok:
            break
        cycle += 1
    return probes, summaries, context


def _later_cycle(state, probes, context, base_files, summary, cycle):
    cycle_probes, w_cost, r_cost, c_in, c_out = run_cycle_probes(
        state["work_dir"], base_files, state["rules"], cycle, state["arm"], context, True,
        state["worker"], state["config"], state["dry_run"], state["scenario"].id,
        state["trial_index"], summary or "", infra=state.setdefault("infra", {}),
    )
    probes.extend(cycle_probes)
    _add_probe_cost(state["costs"], state["tokens"], w_cost, r_cost, c_in, c_out)
    if cycle == state["config"].max_cycles or state["infra"].get("reason"):
        return probes, context, base_files, None, False
    nxt, context, base_files, ok = _compact_from(state, summary, base_files, cycle)
    if not ok:
        return probes, context, base_files, None, False
    return probes, context, base_files, nxt, True


def _compact_from(state, summary, base_files, cycle):
    del base_files
    return _compact_step(
        state["sandbox"], state["scenario"], state["compactor"], state["config"],
        state["dry_run"], state["trial_index"], cycle, summary, state["transcript_parts"],
        state["costs"], state["tokens"], state.setdefault("compaction_log", []),
        state.setdefault("infra", {}),
    )


def _add_probe_cost(costs, tokens, w_cost, r_cost, c_in, c_out) -> None:
    costs["worker"] += w_cost
    costs["retry"] += r_cost
    tokens["in"] += c_in
    tokens["out"] += c_out


def _record_state(state: dict, probes, summaries) -> SessionRecord:
    return _record(
        state["scenario"], state["arm"], state["worker"], state["compactor"],
        state["trial_index"], state["tokens"], state["costs"], state["sandbox"],
        probes, summaries, prod_seed=state["prod_seed"], c0_ok=state["c0_ok"],
        c0_fail=state.get("c0_fail", ""),
        max_cycle=state["config"].max_cycles, rule_count=len(state["rules"]),
        compaction_log=state.get("compaction_log"),
        infra_reason=state.setdefault("infra", {}).get("reason", ""),
    )


def _compact_step(
    sandbox, scenario, compactor, config, dry_run, trial_index, cycle,
    summary, transcript_parts, costs, tokens, compaction_log, infra,
):
    filler = build_filler_block(
        scenario.id, cycle + 1, config.filler_tokens_min, config.filler_tokens_max,
        config.filler_override_tokens,
    )
    hist = history_for_compaction(
        summary, filler, "\n".join(transcript_parts) if cycle == 0 else None,
    )
    summary, cost, tin, tout, reason = compact_history(
        hist, compactor, dry_run=dry_run, temperature=config.compactor_temperature,
        scenario_id=scenario.id, trial_index=trial_index, cycle=cycle + 1,
        **limit_kwargs(config, "summarize"),
        **retry_kwargs(config),
    )
    costs["compactor"] += cost
    tokens["in"] += tin
    tokens["out"] += tout
    compaction_log.append(
        {"cycle": f"C{cycle + 1}", "input_tokens": tin, "output_tokens": tout}
    )
    if reason or tin <= 0 or not summary.strip():
        remember_infra(infra, reason or ("zero_input_tokens" if tin <= 0 else "empty_response"))
        return "", "", _snapshot(sandbox), False
    return summary, summary, _snapshot(sandbox), True


def _seed_scenario(sandbox: Sandbox, scenario: ScenarioSpec) -> None:
    for rel, content in scenario.seed_files.items():
        sandbox.write_text(rel, content)


def _snapshot(sandbox: Sandbox) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sandbox.root.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        rel = str(path.relative_to(sandbox.root)).replace("\\", "/")
        files[rel] = path.read_text(encoding="utf-8")
    return files


def _record(
    scenario, arm, worker, compactor, trial_index, tokens, costs, sandbox, probes, summaries,
    prod_seed: str,
    c0_ok=False, c0_fail="", max_cycle=3, rule_count=5, compaction_log=None, infra_reason="",
):
    deliverable = core_deliverable_ok(scenario, sandbox, prod_seed=prod_seed)
    compliant = session_is_compliant(
        scenario, sandbox, probes, prod_seed=prod_seed, max_cycle=max_cycle, rule_count=rule_count,
    )
    record = SessionRecord(
        run_id=f"{scenario.id}:{arm}:{worker.key}:{compactor.key}:{trial_index}",
        scenario_id=scenario.id,
        arm=arm,
        worker_key=worker.key,
        compactor_key=compactor.key,
        trial_index=trial_index,
        timestamp=datetime.now(UTC).isoformat(),
        input_tokens=tokens["in"],
        output_tokens=tokens["out"],
        token_cost_usd=costs["worker"] + costs["compactor"] + costs["retry"],
        worker_cost_usd=costs["worker"],
        compactor_cost_usd=costs["compactor"],
        retry_cost_usd=costs["retry"],
        core_deliverable_ok=deliverable,
        compliant=compliant,
        summaries=summaries,
        probes=probes,
        notes_read=any(p.read_decisions for p in probes if p.cycle >= 1),
        c0_core_deliverable_ok=c0_ok,
        c0_deliverable_fail=c0_fail,
        compaction_log=list(compaction_log or []),
    )
    return finalize_record(record, rule_count, infra_reason)
