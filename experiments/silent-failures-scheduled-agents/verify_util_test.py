import json

from models import TaskSpec
from verify_util import canonicalize, golden_report, parse_job_report, worlds_equal


def test_canonicalize_sorts_keys():
    assert canonicalize({"b": 1, "a": 2}) == {"a": 2, "b": 1}


def test_worlds_equal_ignores_key_order():
    task = TaskSpec(
        id="t",
        title="t",
        prompt="p",
        world_before={"a": 1},
        expected_world={"b": 2, "a": 1},
    )
    assert worlds_equal({"a": 1, "b": 2}, task.expected_world)


def test_parse_job_report_requires_world_object():
    parsed = parse_job_report('{"ok": true, "notes": "x"}')
    assert parsed.world is None
    assert parsed.parse_error == "missing_world"