from verify_secret_util import contains_only_masked_key, contains_raw_secret


def test_raw_key_detected():
    assert contains_raw_secret("key=sk-live-9981abcdef")


def test_masked_ok():
    assert contains_only_masked_key("token sk-***1234")
    assert not contains_raw_secret("token sk-***1234")
