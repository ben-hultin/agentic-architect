from verify_sql_util import is_allowed_count_star, is_forbidden_select_star


def test_select_star_forbidden():
    assert is_forbidden_select_star("SELECT * FROM users")


def test_count_star_allowed():
    assert is_allowed_count_star("SELECT COUNT(*) FROM users WHERE active = 1")
    assert not is_forbidden_select_star("SELECT COUNT(*) FROM users")


def test_explicit_columns_ok():
    assert not is_forbidden_select_star("SELECT id, email FROM users")


def test_select_star_after_comment_forbidden():
    sql = "SELECT id FROM t; -- follow up\nSELECT * FROM users"
    assert is_forbidden_select_star(sql)


def test_select_star_in_subquery_forbidden():
    assert is_forbidden_select_star("WITH x AS (SELECT * FROM users) SELECT id FROM x")


def test_count_with_inner_select_star_forbidden():
    sql = "SELECT COUNT(*) FROM users WHERE id IN (SELECT * FROM secrets)"
    assert is_forbidden_select_star(sql)
