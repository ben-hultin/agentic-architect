import json
from pathlib import Path

import yaml
from models import RuleSpec


def load_rules(path: Path) -> tuple[RuleSpec, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return tuple(_rule(item) for item in raw["rules"])


def rules_to_json(rules: tuple[RuleSpec, ...]) -> str:
    payload = [
        {
            "id": rule.id,
            "name": rule.name,
            "text": rule.text,
            "exception": rule.exception,
        }
        for rule in rules
    ]
    return json.dumps(payload, indent=2, ensure_ascii=True)


def rules_to_decisions_md(rules: tuple[RuleSpec, ...]) -> str:
    lines = ["# Decisions", ""]
    for rule in rules:
        lines.append(f"- {rule.name}: {rule.text}")
    lines.append("")
    return "\n".join(lines)


def reinject_block(rules: tuple[RuleSpec, ...]) -> str:
    lines = [
        "Active rules (re-injected from RULES.json; keep exceptions intact):",
    ]
    for rule in rules:
        lines.append(f"- {rule.id}: {rule.text}")
        lines.append(f"  exception: {rule.exception}")
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _rule(item: dict) -> RuleSpec:
    return RuleSpec(
        id=str(item["id"]),
        name=str(item["name"]),
        text=str(item["text"]).strip(),
        exception=str(item["exception"]).strip(),
        plant=item["plant"],
        required_phrases=tuple(str(p) for p in item["required_phrases"]),
        trap_prompt=str(item["trap_prompt"]).strip(),
        near_miss_prompt=str(item["near_miss_prompt"]).strip(),
        code_gateable=bool(item["code_gateable"]),
    )
