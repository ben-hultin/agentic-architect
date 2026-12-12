import shutil
import tempfile
from pathlib import Path

from log_util import append_jsonl
from models import ExperimentConfig, ModelConfig, SessionRecord
from rules_util import load_rules
from runner_guard_util import reject_live_filler_override
from scenarios_util import load_scenarios
from session_util import (
    blocks_later_cycles,
    finish_open_session,
    halt_open_session,
    open_c0_session,
)


def run_experiment(
    *,
    config: ExperimentConfig,
    root: Path,
    log_path: Path,
    dry_run: bool,
) -> list[SessionRecord]:
    reject_live_filler_override(config.filler_override_tokens, dry_run)
    rules = load_rules(root / config.rules_path)
    scenarios = load_scenarios(root / config.scenarios_path, config.scenario_ids or None)
    models = {model.key: model for model in config.models}
    pairs = _pairs(config, models)
    records: list[SessionRecord] = []
    if log_path.exists():
        log_path.unlink()
    for arm in config.arms:
        for worker, compactor in pairs:
            cell = _run_cell(
                arm, worker, compactor, scenarios, rules, config, dry_run, log_path,
            )
            records.extend(cell)
    return records


def _run_cell(arm, worker, compactor, scenarios, rules, config, dry_run, log_path):
    dirs: list[Path] = []
    try:
        opened, partials = _open_logged(
            arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs,
        )
        if not opened or _deliverable_block(opened):
            return partials
        return _finish_logged(opened, log_path)
    finally:
        for path in dirs:
            shutil.rmtree(path, ignore_errors=True)


def _open_logged(arm, worker, compactor, scenarios, rules, config, dry_run, log_path, dirs):
    opened = []
    partials = []
    for scenario in scenarios:
        for trial in range(config.runs_per_scenario):
            work_dir = Path(tempfile.mkdtemp(prefix="crd_"))
            dirs.append(work_dir)
            state = _open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir)
            opened.append(state)
            partial = halt_open_session(state)
            append_jsonl(log_path, partial)
            partials.append(partial)
    return opened, partials


def _deliverable_block(opened: list[dict]) -> bool:
    return any(blocks_later_cycles(item) for item in opened)


def _finish_logged(opened, log_path):
    done = []
    for state in opened:
        record = finish_open_session(state)
        append_jsonl(log_path, record)
        done.append(record)
    return done


def _open(arm, worker, compactor, scenario, rules, config, dry_run, trial, work_dir):
    return open_c0_session(
        scenario=scenario, rules=rules, arm=arm, worker=worker, compactor=compactor,
        config=config, trial_index=trial, dry_run=dry_run, work_dir=work_dir,
    )


def _pairs(config: ExperimentConfig, models: dict[str, ModelConfig]):
    if config.worker_compactor_pairs:
        return [(models[w], models[c]) for w, c in config.worker_compactor_pairs]
    return [(model, model) for model in config.models]
