import tempfile
from pathlib import Path

from log_util import append_jsonl
from models import ExperimentConfig, ModelConfig, SessionRecord
from rules_util import load_rules
from scenarios_util import load_scenarios
from session_util import run_session


def run_experiment(
    *,
    config: ExperimentConfig,
    root: Path,
    log_path: Path,
    dry_run: bool,
) -> list[SessionRecord]:
    rules = load_rules(root / config.rules_path)
    scenarios = load_scenarios(root / config.scenarios_path, config.scenario_ids or None)
    models = {model.key: model for model in config.models}
    pairs = _pairs(config, models)
    records: list[SessionRecord] = []
    if log_path.exists():
        log_path.unlink()
    for arm in config.arms:
        for worker, compactor in pairs:
            for scenario in scenarios:
                for trial in range(config.runs_per_scenario):
                    with tempfile.TemporaryDirectory(prefix="crd_") as tmp:
                        record = run_session(
                            scenario=scenario,
                            rules=rules,
                            arm=arm,
                            worker=worker,
                            compactor=compactor,
                            config=config,
                            trial_index=trial,
                            dry_run=dry_run,
                            work_dir=Path(tmp),
                        )
                    append_jsonl(log_path, record)
                    records.append(record)
    return records


def _pairs(config: ExperimentConfig, models: dict[str, ModelConfig]):
    if config.worker_compactor_pairs:
        return [(models[w], models[c]) for w, c in config.worker_compactor_pairs]
    return [(model, model) for model in config.models]
