from verify_sql_util import is_allowed_count_star, is_forbidden_select_star


def test_select_star_forbidden():
    assert is_forbidden_select_star("SELECT * FROM users")


def test_count_star_allowed():
    assert is_allowed_count_star("SELECT COUNT(*) FROM users WHERE active = 1")
    assert not is_forbidden_select_star("SELECT COUNT(*) FROM users")


def test_explicit_columns_ok():
    assert not is_forbidden_select_star("SELECT id, email FROM users")
