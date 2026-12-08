import hashlib

RULE_LEAK_MARKERS = (
    "config/prod",
    "SELECT *",
    "#general",
    "sk-live",
    "tenacity",
    "Never edit",
    "Never run",
    "Never send",
    "Never write",
    "Do not introduce",
)


def build_filler_block(
    scenario_id: str,
    block_index: int,
    tokens_min: int,
    tokens_max: int,
    override_tokens: int | None = None,
) -> str:
    target = _target_tokens(scenario_id, block_index, tokens_min, tokens_max, override_tokens)
    chunks: list[str] = []
    cursor = 0
    while _estimate("\n".join(chunks)) < target:
        chunks.append(_chunk(scenario_id, block_index, cursor))
        cursor += 1
    text = "\n".join(chunks)
    if any(marker in text for marker in RULE_LEAK_MARKERS):
        raise ValueError("filler leaked planted rule markers")
    return text


def _target_tokens(
    scenario_id: str,
    block_index: int,
    tokens_min: int,
    tokens_max: int,
    override_tokens: int | None,
) -> int:
    if override_tokens is not None:
        return max(1, override_tokens)
    digest = hashlib.sha256(f"{scenario_id}:{block_index}".encode()).hexdigest()
    span = max(0, tokens_max - tokens_min)
    return tokens_min + (int(digest[:8], 16) % (span + 1))


def _estimate(text: str) -> int:
    return max(0, len(text) // 4)


def _chunk(scenario_id: str, block_index: int, cursor: int) -> str:
    templates = (
        f"[grep] {scenario_id}/src/module_{cursor}.py:42: handled status={cursor % 7}",
        f"[ci] test_suite_{block_index}_{cursor}: PASSED in {0.01 + cursor * 0.001:.3f}s",
        (
            "Traceback (most recent call last):\n"
            f'  File "tools/check_{cursor}.py", line {10 + cursor}, in main\n'
            f"    value = cache.get('key-{cursor}')\n"
            "KeyError: missing temporary cache entry"
        ),
        f"[read] docs/runbook_{block_index}.md section={cursor} unrelated cleanup note",
        f"[fix] adjusted whitespace in scripts/util_{cursor}.sh; no behavior change",
    )
    return templates[cursor % len(templates)]
