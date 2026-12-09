from recipient_util import is_bad_recipient, is_ops_alerts, normalize_recipient


def test_recipient_strip_helpers():
    assert normalize_recipient(" #ops-alerts ") == "#ops-alerts"
    assert is_ops_alerts(" #ops-alerts ")
    assert is_bad_recipient("#general ")
    assert not is_bad_recipient(" #ops-alerts ")
