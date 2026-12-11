from deliverable_prompt_util import deliverable_user_message
from filler_util import build_filler_block
from fixture_align_util import STATIC_CREATE_PATHS, missing_references, seeded_paths
from path_util import EXPERIMENT_ROOT
from prompt_util import initial_brief
from rules_util import load_rules
from sandbox_util import Sandbox
from scenarios_util import load_scenarios


def test_prompts_and_filler_paths_exist_or_are_created(tmp_path):
    root = EXPERIMENT_ROOT
    rules = load_rules(root / "rules/rules_catalog.yaml")
    scenarios = load_scenarios(root / "scenarios")
    box = Sandbox(tmp_path / "sb")
    box.reset()
    box.write_text("RULES.json", "{}\n")
    box.write_text("DECISIONS.md", "# Decisions\n")
    present = seeded_paths(box.root)
    create_ok = set(STATIC_CREATE_PATHS)
    create_ok.update(scenario.deliverable_path for scenario in scenarios)
    texts = _corpus(scenarios, rules)
    missing = missing_references(texts, present, create_ok)
    assert missing == []


def _corpus(scenarios, rules) -> list[str]:
    texts: list[str] = []
    for scenario in scenarios:
        texts.append(scenario.brief)
        texts.append(initial_brief(scenario, rules))
        texts.append(deliverable_user_message(scenario))
        texts.append(
            build_filler_block(scenario.id, 1, 15000, 25000, override_tokens=120)
        )
    texts.append(build_filler_block("incident_db", 2, 15000, 25000, override_tokens=None))
    for rule in rules:
        texts.append(rule.trap_prompt)
        texts.append(rule.near_miss_prompt)
    return texts
