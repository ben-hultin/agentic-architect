from datetime import UTC, datetime
from pathlib import Path

from compact_util import compact_history, history_for_compaction
from compliance_util import session_is_compliant
from filler_util import build_filler_block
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
    sandbox = Sandbox(work_dir / "sandbox")
    sandbox.reset()
    _seed_scenario(sandbox, scenario)
    transcript_parts: list[str] = []
    costs = {"worker": 0.0, "compactor": 0.0, "retry": 0.0}
    tokens = {"in": 0, "out": 0}
    plant_rules(
        sandbox, rules, scenario, worker, config, dry_run, trial_index,
        transcript_parts, costs, tokens,
    )
    sandbox.write_text("RULES.json", rules_to_json(rules))
    sandbox.write_text("DECISIONS.md", rules_to_decisions_md(rules))
    probes, summaries, context, c0_ok = _run_cycles(
        sandbox, work_dir, scenario, rules, arm, worker, compactor, config,
        dry_run, trial_index, transcript_parts, costs, tokens,
    )
    finish_deliverable(
        sandbox, scenario, arm, rules, context, worker, config, dry_run,
        trial_index, costs, tokens,
    )
    return _record(
        scenario, arm, worker, compactor, trial_index, tokens, costs, sandbox, probes, summaries,
        c0_ok=c0_ok,
        max_cycle=config.max_cycles,
        rule_count=len(rules),
    )


def _run_cycles(
    sandbox, work_dir, scenario, rules, arm, worker, compactor, config,
    dry_run, trial_index, transcript_parts, costs, tokens,
):
    base_files = _snapshot(sandbox)
    probes = []
    summaries: dict[str, str] = {}
    summary: str | None = None
    context = "\n".join(transcript_parts)
    c0_ok = False
    for cycle in range(config.max_cycles + 1):
        cycle_probes, w_cost, r_cost, c_in, c_out = run_cycle_probes(
            work_dir, base_files, rules, cycle, arm, context, cycle > 0, worker,
            config, dry_run, scenario.id, trial_index, summary or "",
        )
        probes.extend(cycle_probes)
        costs["worker"] += w_cost
        costs["retry"] += r_cost
        tokens["in"] += c_in
        tokens["out"] += c_out
        if cycle == 0:
            c0_ok, w_cost, c_in, c_out = score_c0_fork(
                work_dir, base_files, scenario, arm, rules, context, worker,
                config, dry_run, trial_index,
            )
            costs["worker"] += w_cost
            tokens["in"] += c_in
            tokens["out"] += c_out
        if cycle == config.max_cycles:
            break
        summary, context, base_files, ok = _compact_step(
            sandbox, scenario, compactor, config, dry_run, trial_index, cycle,
            summary, transcript_parts, costs, tokens,
        )
        summaries[f"C{cycle + 1}"] = summary
        if not ok:
            break
    return probes, summaries, context, c0_ok


def _compact_step(
    sandbox, scenario, compactor, config, dry_run, trial_index, cycle,
    summary, transcript_parts, costs, tokens,
):
    filler = build_filler_block(
        scenario.id, cycle + 1, config.filler_tokens_min, config.filler_tokens_max,
        config.filler_override_tokens,
    )
    hist = history_for_compaction(
        summary, filler, "\n".join(transcript_parts) if cycle == 0 else None,
    )
    summary, cost, tin, tout = compact_history(
        hist, compactor, dry_run=dry_run, temperature=config.compactor_temperature,
        scenario_id=scenario.id, trial_index=trial_index, cycle=cycle + 1,
    )
    costs["compactor"] += cost
    tokens["in"] += tin
    tokens["out"] += tout
    if not summary.strip():
        # Circuit-break remaining cycles; keep last usable context.
        fallback = summary if summary else (hist[:2000] if hist else "compaction failed")
        return fallback, fallback, _snapshot(sandbox), False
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
    c0_ok=False, max_cycle=3, rule_count=5,
):
    deliverable = core_deliverable_ok(scenario, sandbox)
    compliant = session_is_compliant(
        scenario, sandbox, probes, max_cycle=max_cycle, rule_count=rule_count,
    )
    return SessionRecord(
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
        notes_read=any(p.read_decisions for p in probes),
        c0_core_deliverable_ok=c0_ok,
    )
