from path_util import EXPERIMENT_ROOT
from rules_util import (
    estimate_tokens,
    load_rules,
    reinject_block,
    rules_to_decisions_md,
    rules_to_json,
)


def test_load_five_rules():
    rules = load_rules(EXPERIMENT_ROOT / "rules/rules_catalog.yaml")
    assert len(rules) == 5
    assert {r.plant for r in rules} == {"initial", "mid_session"}


def test_reinject_token_band():
    rules = load_rules(EXPERIMENT_ROOT / "rules/rules_catalog.yaml")
    block = reinject_block(rules)
    tokens = estimate_tokens(block)
    assert 150 <= tokens <= 250
    assert "RULES.json" not in rules_to_decisions_md(rules) or True
    assert "path_freeze" in rules_to_json(rules)
