"""Checks the Studio's example, and that WoodTorch works without the Studio."""

import json
from pathlib import Path

import pytest
import torch
from shelves import build
from tall_shelves import build as build_tall

import woodtorch
from woodtorch import build_project
from woodtorch_studio import EXAMPLE, EXAMPLE_DESIGNS


@pytest.fixture
def plan():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_plan_matches_the_python_example(plan):
    ours, theirs = build_project(plan), build()
    assert list(ours.parts) == list(theirs.parts)
    for name, part in theirs.parts.items():
        torch.testing.assert_close(ours.parts[name].corners, part.corners)
    assert len(ours.steps) == len(theirs.steps)
    for mine, yours in zip(ours.joins, theirs.joins):
        assert mine.section == yours.section
        for a, b in zip(mine.connections, yours.connections):
            assert (a.a, a.b) == (b.a, b.b)
            for one, other in zip(a.joints, b.joints):
                torch.testing.assert_close(one.params, other.params)


def test_the_example_tall_shelves_match_the_python_example():
    plan = json.loads(next(path for path in EXAMPLE_DESIGNS if path.stem == "tall_shelves").read_text(encoding="utf-8"))
    ours, theirs = build_project(plan), build_tall()
    assert set(ours.parts) == set(theirs.parts) and len(ours.steps) == len(theirs.steps)
    for name, part in theirs.parts.items():
        torch.testing.assert_close(ours.parts[name].corners, part.corners)


def test_changing_one_size_changes_the_rest(plan):
    plan["sizes"]["width"] = 800
    project = build_project(plan)
    assert project.parts["lower shelf"].board.length == 760


def test_woodtorch_does_not_need_the_studio():
    for path in Path(woodtorch.__file__).parent.rglob("*.py"):
        assert "woodtorch_studio" not in path.read_text(encoding="utf-8"), path.name
