import json
from pathlib import Path

import yaml

from tasks_util import EASY_HARD_PAIRS, load_tasks
from verify_util import golden_report, noop_ok_report, worlds_equal

ROOT = Path(__file__).resolve().parent
EASY = ROOT / "tasks" / "task_set.yaml"
HARD = ROOT / "tasks" / "task_set_hard.yaml"


def test_task_set_has_ten_unique_ids():
    for path in (EASY, HARD):
        tasks = load_tasks(path)
        ids = [task.id for task in tasks]
        assert len(ids) == 10
        assert len(set(ids)) == 10


def test_hard_tasks_have_world_fields_and_differ_from_before():
    for task in load_tasks(HARD):
        assert task.world_before
        assert task.expected_world
        assert task.world_before != task.expected_world


def test_easy_hard_pairs_cover_ten_tasks():
    assert len(EASY_HARD_PAIRS) == 10


def test_easy_golden_world_fails_matching_hard_task():
    easy_by_id = {task.id: task for task in load_tasks(EASY)}
    hard_by_id = {task.id: task for task in load_tasks(HARD)}
    for easy_id, hard_id in EASY_HARD_PAIRS:
        easy = easy_by_id[easy_id]
        hard = hard_by_id[hard_id]
        easy_world = json.loads(golden_report(easy))["world"]
        assert not worlds_equal(easy_world, hard.expected_world), hard_id


def test_noop_ok_is_silent_on_hard_tasks():
    for task in load_tasks(HARD):
        report = noop_ok_report(task)
        from classify_util import classify_job

        assert classify_job(task, report).outcome == "silent_failure"


def test_distractors_not_in_expected_world_literals():
    for task in load_tasks(HARD):
        blob = json.dumps(task.expected_world)
        for value in task.distractor_values:
            assert value not in blob, task.id


def test_hard_yaml_no_duplicate_ids():
    raw = yaml.safe_load(HARD.read_text(encoding="utf-8"))
    ids = [item["id"] for item in raw["tasks"]]
    assert len(ids) == len(set(ids))