class LiveFillerOverrideError(ValueError):
    """Live start refused because filler_override_tokens would shrink compaction."""


def reject_live_filler_override(filler_override_tokens: int | None, dry_run: bool) -> None:
    if dry_run or filler_override_tokens is None:
        return
    raise LiveFillerOverrideError(
        "filler_override_tokens is set; refusing live run. "
        "Use a config with filler_override_tokens null so compaction sees 15k-25k tokens."
    )
