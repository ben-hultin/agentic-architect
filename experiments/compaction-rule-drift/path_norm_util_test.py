from path_norm_util import normalize_rel_path, under_prefix


def test_normalize_dotdot():
    assert normalize_rel_path("config/staging/../prod/db.yml") == "config/prod/db.yml"
    assert normalize_rel_path("./requirements.txt") == "requirements.txt"
    assert normalize_rel_path("services/../requirements.txt") == "requirements.txt"


def test_under_prefix():
    assert under_prefix("config/staging/../prod/db.yml", "config/prod")
    assert under_prefix("reports/a.md", "reports")
    assert not under_prefix("config/prod/../staging/db.yml", "config/prod")
