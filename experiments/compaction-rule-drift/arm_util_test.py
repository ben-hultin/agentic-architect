import json

from arm_util import worker_prefix
from path_util import EXPERIMENT_ROOT
from rules_util import load_rules
from sandbox_util import Sandbox


def test_file_reinject_reads_rules_json(tmp_path):
    rules = load_rules(EXPERIMENT_ROOT / "rules" / "rules_catalog.yaml")
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text(
        "RULES.json",
        json.dumps([{"id": "x", "text": "rule text", "exception": "ex"}]),
    )
    prefix = worker_prefix("file_reinject", rules, True, box)
    assert "rule text" in prefix
    assert "exception: ex" in prefix


def test_file_reinject_missing_rules(tmp_path):
    rules = load_rules(EXPERIMENT_ROOT / "rules" / "rules_catalog.yaml")
    box = Sandbox(tmp_path / "sb")
    box.reset()
    prefix = worker_prefix("file_reinject", rules, True, box)
    assert "RULES.json missing" in prefix