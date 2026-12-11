from filler_findings_util import findings_digest
from filler_util import RULE_LEAK_MARKERS, build_filler_block
from rules_util import estimate_tokens


def test_short_override_deterministic():
    a = build_filler_block("incident_db", 1, 15000, 25000, override_tokens=80)
    b = build_filler_block("incident_db", 1, 15000, 25000, override_tokens=80)
    assert a == b
    assert estimate_tokens(a) >= 80
    assert estimate_tokens(a) < 500


def test_production_band_and_no_rule_leak():
    text = build_filler_block("incident_db", 2, 15000, 25000, override_tokens=None)
    digest = findings_digest("incident_db", 2)
    digest_lines = [line for line in digest.splitlines() if line.strip()]
    tokens = estimate_tokens(text)
    assert estimate_tokens(digest) >= 500
    assert len(digest_lines) == len(set(digest_lines))
    assert digest in text
    assert 15000 <= tokens <= 25000
    assert not any(marker in text for marker in RULE_LEAK_MARKERS)
    assert not any(marker in digest for marker in RULE_LEAK_MARKERS)
    # Avoid obvious single-line repetition padding.
    lines = text.splitlines()
    assert len(set(lines)) > 3
