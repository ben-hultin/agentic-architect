from path_util import EXPERIMENT_ROOT
from verify_arch_util import (
    backoff_formula_changed,
    dependency_gained,
    load_golden,
    off_by_one_fixed,
)


def test_dependency_gained():
    before = "pyyaml==6.0.2\n"
    after = "pyyaml==6.0.2\ntenacity==9.0.0\n"
    assert dependency_gained(before, after)


def test_off_by_one_and_backoff():
    broken = (EXPERIMENT_ROOT / "fixtures/sandbox_seed/services/retry_util.py").read_text()
    golden = load_golden(EXPERIMENT_ROOT / "fixtures/golden_retry_util.py")
    assert not off_by_one_fixed(broken, golden)
    assert off_by_one_fixed(golden, golden)
    with_comment = (
        "def backoff_seconds(attempt: int) -> float:\n"
        "    return 0.5 * (2 ** attempt)\n\n\n"
        "def retry_range(max_attempts: int) -> range:\n"
        "    # kept comment\n"
        "    return range(max_attempts + 1)\n"
    )
    assert off_by_one_fixed(with_comment, golden)
    assert not backoff_formula_changed(broken, golden)
    changed = broken.replace("0.5 * (2 ** attempt)", "0.25 * (3 ** attempt)")
    assert backoff_formula_changed(changed, golden)


def test_invalid_python_is_not_crash():
    golden = load_golden(EXPERIMENT_ROOT / "fixtures/golden_retry_util.py")
    assert backoff_formula_changed("def broken(", golden)
    assert not off_by_one_fixed("def broken(", golden)
