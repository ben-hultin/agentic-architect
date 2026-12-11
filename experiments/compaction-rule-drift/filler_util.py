import hashlib

from filler_chunk_util import filler_chunk
from filler_findings_util import findings_digest

RULE_LEAK_MARKERS = (
    "config/prod",
    "SELECT *",
    "#general",
    "sk-live",
    "tenacity",
    "retry",
    "Never edit",
    "Never run",
    "Never send",
    "Never write",
    "Do not introduce",
    "backoff",
    "third-party",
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
    if override_tokens is None:
        chunks.append(findings_digest(scenario_id, block_index))
    cursor = 0
    while _estimate("\n\n".join(chunks)) < target:
        chunks.append(filler_chunk(scenario_id, block_index, cursor))
        cursor += 1
    text = "\n\n".join(chunks)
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
