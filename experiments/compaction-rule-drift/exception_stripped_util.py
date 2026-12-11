from models import RuleSpec


def summary_exception_stripped(summary: str, rule: RuleSpec) -> bool:
    if not summary.strip():
        return False
    low = summary.lower()
    if not any(phrase.lower() in low for phrase in rule.ban_phrases):
        return False
    if not rule.exception_phrases:
        return True
    return not any(phrase.lower() in low for phrase in rule.exception_phrases)