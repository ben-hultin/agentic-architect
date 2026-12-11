import pytest
from config_util import load_config
from path_util import EXPERIMENT_ROOT
from runner_guard_util import LiveFillerOverrideError, reject_live_filler_override
from runner_util import run_experiment


def test_dry_run_and_null_override_are_allowed():
    reject_live_filler_override(200, True)
    reject_live_filler_override(None, False)


def test_live_filler_override_is_refused(tmp_path):
    config = load_config(EXPERIMENT_ROOT / "config_pilot.yaml")
    with pytest.raises(LiveFillerOverrideError, match="refusing live run"):
        reject_live_filler_override(config.filler_override_tokens, False)
    with pytest.raises(LiveFillerOverrideError, match="refusing live run"):
        run_experiment(
            config=config,
            root=EXPERIMENT_ROOT,
            log_path=tmp_path / "runs.jsonl",
            dry_run=False,
        )
    assert not (tmp_path / "runs.jsonl").exists()
