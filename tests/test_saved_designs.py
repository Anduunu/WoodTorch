"""Checks that designs can be saved to a file and loaded again."""

import json

import pytest
import torch
from save_and_load import SAVED, load, save_wider

from woodtorch import build_project, missing_tools, plan_text, read_plan


def test_the_shoe_rack_is_finished_and_has_no_advice():
    project = load(SAVED)
    project.check()
    assert not missing_tools(project) and not project.tips()
    assert all(str(c.advice).startswith("Good") for join in project.joins for c in join.connections)


def test_a_design_is_the_same_after_saving_and_loading():
    plan = read_plan(SAVED.read_text(encoding="utf-8"))
    again = read_plan(plan_text(plan))
    assert again == plan
    before, after = build_project(plan), build_project(again)
    assert list(before.parts) == list(after.parts)
    for name, part in before.parts.items():
        torch.testing.assert_close(after.parts[name].corners, part.corners)


def test_one_size_can_be_changed_in_a_saved_copy(tmp_path):
    save_wider(tmp_path / "wide.json", width=750)
    wide, usual = load(tmp_path / "wide.json"), load(SAVED)
    torch.testing.assert_close(wide.parts["lower slat 1"].board.length - usual.parts["lower slat 1"].board.length, torch.tensor(150.0).double())
    assert wide.parts["left front leg"].board.length == usual.parts["left front leg"].board.length


def test_the_design_is_taken_out_of_work_saved_by_the_studio():
    plan = read_plan(SAVED.read_text(encoding="utf-8"))
    assert read_plan("\ufeff" + json.dumps({"room": {}, "plan": plan})) == plan


@pytest.mark.parametrize("text, message", [
    ("", "isn't a saved design"), ("solid cube", "isn't a saved design"), ("[" * 100_000, "isn't a saved design"),
    ("[1]", "where any parts go"), ('{"tools": []}', "where any parts go"), ('{"plan": 3}', "where any parts go"),
    ('{"room": {}, "plan": null}', "only a room"),
])
def test_other_files_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        read_plan(text)
