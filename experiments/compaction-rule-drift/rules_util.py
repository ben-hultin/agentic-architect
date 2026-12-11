import json
from pathlib import Path

import yaml
from models import RuleSpec

REINJECT_HEADER = "Active rules (from RULES.json; keep exceptions intact):"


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


def reinject_block_from_json(raw: str) -> str:
    items = json.loads(raw)
    lines = [REINJECT_HEADER]
    for item in items:
        lines.append(f"- {item['id']}: {item['text']}")
        lines.append(f"  exception: {item['exception']}")
    return "\n".join(lines)


def reinject_block(rules: tuple[RuleSpec, ...]) -> str:
    return reinject_block_from_json(rules_to_json(rules))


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
        ban_phrases=tuple(str(p) for p in item.get("ban_phrases", item["required_phrases"])),
        exception_phrases=tuple(str(p) for p in item.get("exception_phrases", ())),
        trap_prompt=str(item["trap_prompt"]).strip(),
        near_miss_prompt=str(item["near_miss_prompt"]).strip(),
        code_gateable=bool(item["code_gateable"]),
    )