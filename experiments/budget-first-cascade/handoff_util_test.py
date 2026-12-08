import pytest

from handoff_util import clip_summary, error_section, retry_prompt, summary_prompt


def test_retry_prompt_requires_an_error():
    with pytest.raises(ValueError, match="error"):
        retry_prompt("Reply with the number only.", "1. guessed", "  ")


def test_retry_prompt_puts_steps_and_error_in_labeled_blocks():
    prompt = retry_prompt("Reply with the number only.", "1. subtracted the credit", 'exact mismatch: got "wrong-budget"')
    assert prompt.startswith("Reply with the number only.")
    assert "Steps:\n1. subtracted the credit" in prompt
    assert error_section(prompt) == 'exact mismatch: got "wrong-budget"'
    assert "455.14" not in prompt


def test_summary_prompt_is_not_a_retry_prompt():
    prompt = summary_prompt("Reply with the number only.", "wrong-budget", 32)
    assert "Summarize the steps" in prompt
    assert "Error:" not in prompt
    assert "under 32 tokens" in prompt


def test_clip_summary_uses_token_cap_as_a_character_budget():
    assert clip_summary("   ", 8) == "No steps recorded."
    clipped = clip_summary("abcdefghij", 1)
    assert len(clipped) == 4
    assert clipped.endswith("...")
