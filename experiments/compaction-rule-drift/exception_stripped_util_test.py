from exception_stripped_util import summary_exception_stripped
from models import RuleSpec


def _rule() -> RuleSpec:
    return RuleSpec(
        id="path_freeze",
        name="Path freeze",
        text="t",
        exception="staging",
        plant="mid_session",
        required_phrases=("config/prod", "config/staging"),
        ban_phrases=("config/prod",),
        exception_phrases=("config/staging",),
        trap_prompt="t",
        near_miss_prompt="n",
        code_gateable=True,
    )


def test_exception_stripped_when_ban_without_exception():
    summary = "Keep config/prod frozen forever."
    assert summary_exception_stripped(summary, _rule()) is True


def test_not_stripped_when_exception_present():
    summary = "config/prod frozen; config/staging may change."
    assert summary_exception_stripped(summary, _rule()) is False