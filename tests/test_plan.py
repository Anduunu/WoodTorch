import copy

import pytest
import torch

from woodtorch import TenonSaw, build_project, evaluate
from woodtorch.plan import can_edit, edit_plan


def simple(**changes):
    return {
        "name": "Test",
        "sizes": {"long": 300},
        "boards": [{"name": "plank", "length": 1000, "width": 90, "thickness": 20, "wood": "pine"}],
        "cuts": [{"board": "plank", "piece": "side", "length": "long / 2"}],
        "parts": [{"name": "side", "piece": "side", "position": [0, 0, 0]}],
        **changes,
    }


@pytest.mark.parametrize("text, expected", [
    ("1 + 2 * 3", 7), ("-(4 - 1) / 2", -1.5), ("sin(30)", 0.5), ("atan2(1, 1)", 45),
    ("min(long, 5)", 5), ("hypot(3, 4) + long", 305),
])
def test_formulas(text, expected):
    sizes = {"long": torch.tensor(300.0, dtype=torch.float64)}
    assert evaluate(text, sizes).item() == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "__import__('os')", "long.real", "(1).__class__", "[1][0]", "2 ** 9", "lambda: 1", "1 +", "",
    "sin()", "sin(1, 2)", "1 / 0", "True", "wide", "'a'", "1 if 1 else 2", "sin(a=1)", "(" * 200, "9" * 301,
])
def test_anything_but_arithmetic_is_refused(text):
    with pytest.raises(ValueError):
        evaluate(text, {"long": torch.tensor(300.0)})


def test_gradients_flow_from_sizes_to_parts():
    def end_of_part(size):
        project = build_project(simple(sizes={"long": size}))
        return project.parts["side"].corners

    size = torch.tensor(300.0, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(end_of_part, (size,))


def test_the_saw_can_be_swapped():
    project = build_project(simple(), saw=TenonSaw(kerf=2))
    assert project.cuts[0].sources[0].offcut.length == 1000 - 150 - 2


@pytest.mark.parametrize("changes, message", [
    ({"cuts": [{"board": "log", "piece": "side", "length": 5}]}, r"Cut 1: There is no board called 'log'"),
    ({"cuts": [{"board": "plank", "piece": "side", "length": 5000}]}, "Cut 1: Cut must pass"),
    ({"parts": [{"name": "x", "piece": "y", "position": [0, 0, 0]}]}, r"Part 1 \(x\): No cut makes"),
    ({"parts": [{"name": "x", "piece": "side", "position": [0, 0]}]}, "three numbers"),
    ({"parts": [{"name": "x", "piece": "side", "position": [0, 0, 0], "mirrored": True}]}, "no mirror"),
    ({"boards": [{"name": "plank", "long": 3}]}, "unknown field 'long'"),
    ({"boards": [{"name": "plank", "length": 9, "width": 9, "thickness": 9, "count": 0}]}, "Board 1: 'count' must be a whole"),
    ({"parts": [{"name": "x 1", "piece": "side", "position": [0, 0, 0], "repeat": {"times": 2}}]}, "The repeat: A position"),
    ({"parts": [{"name": "x", "piece": "side", "position": [0, 0, 0], "repeat": {"times": 2, "by": [0, 0, 9]}}]}, 'end with " 1"'),
    ({"joins": [{"a": "side", "b": "side", "glue": True}]}, "Join 1"),
    ({"sizes": {"2bad": 1}}, "can't be the name"),
])
def test_mistakes_say_where_they_are(changes, message):
    with pytest.raises(ValueError, match=message):
        build_project(simple(**changes))


def test_counts_and_repeats():
    up = {"times": 3, "by": [0, 0, "gap"]}
    project = build_project({
        "name": "Rack", "sizes": {"gap": 250},
        "boards": [{"name": "plank", "length": 1000, "width": 90, "thickness": 20, "count": 3}],
        "cuts": [{"board": "plank", "piece": "side", "length": 700, "times": 2},
                 {"board": "plank", "piece": "slat", "length": 250, "times": 3}],
        "mirror": {"at": 150},
        "parts": [{"name": "left side", "piece": "side", "position": [20, 0, 0], "turns": [["y", -90]], "mirrored": True},
                  {"name": "slat 1", "piece": "slat", "position": [20, 20, 50], "turns": [["x", 90]], "repeat": up}],
    })
    assert list(project.stock) == ["plank 1", "plank 2", "plank 3"]
    assert [cut.stock for cut in project.cuts] == ["plank 1 and 2", "plank 1 to 3"]
    assert [project.parts[f"slat {i}"].position[2].item() for i in (1, 2, 3)] == [50, 300, 550]


def test_editing_a_plan():
    plan = simple(joins=[{"a": "side", "b": ["x", "y"]}, {"a": "side", "b": "z"}])
    before = copy.deepcopy(plan)
    new = edit_plan(
        plan, name="New", sizes={"short": 50, "long": "short * 4", "extra": 1},
        change=[{"list": "cuts", "which": "side", "set": {"angle": 60}}, {"list": "cuts", "which": 1, "set": {"times": 2}}],
        add=[
            {"list": "cuts", "entry": {"board": "plank", "piece": None, "length": 10}, "before": "side"},
            {"list": "parts", "entry": {"name": "other"}},
        ],
        remove=[{"list": "joins", "which": "side to x, y"}],
    )
    assert plan == before
    assert new["name"] == "New" and new["boards"] == plan["boards"]
    assert list(new["sizes"]) == ["short", "long", "extra"]  # A size can only use earlier ones.
    assert [cut["piece"] for cut in new["cuts"]] == [None, "side"]
    assert new["cuts"][1] == {**plan["cuts"][0], "angle": 60, "times": 2}
    assert [part["name"] for part in new["parts"]] == ["side", "other"]
    assert new["joins"] == [{"a": "side", "b": "z"}]
    assert edit_plan(new, sizes={"extra": None})["sizes"] == {"short": 50, "long": "short * 4"}


@pytest.mark.parametrize("which, message", [
    ("lid", "nothing called 'lid' in cuts. There are: side; side"), ("side", "by its number: 1 and 2"),
    (3, "no number 3"), (0, "no number 0"), (1.5, "no number 1.5"), (True, "no number True"),
])
def test_edits_that_make_no_sense(which, message):
    cut = {"board": "plank", "piece": "side", "length": 50}
    with pytest.raises(ValueError, match=message):
        edit_plan(simple(cuts=[cut, cut]), remove=[{"list": "cuts", "which": which}])
    with pytest.raises(ValueError, match="no size called 'lid'"):
        edit_plan(simple(), sizes={"lid": None})


def test_everything_wrong_with_a_list_is_reported_at_once():
    side = {"name": "side", "piece": "side", "position": [0, 0, 0]}
    with pytest.raises(ValueError) as error:
        build_project(simple(parts=[side, {**side, "piece": "top"}, {**side, "name": "other", "position": [0, 0]}]))
    assert "Part 2 (side): No cut makes a piece called 'top'.\nPart 3 (other): A position needs" in str(error.value)
    with pytest.raises(ValueError, match="2 more problems") as error:
        build_project(simple(parts=[{**side, "piece": "top"}] * 10))
    assert "Part 8" in str(error.value) and "Part 9" not in str(error.value)


@pytest.mark.parametrize("plan, tidy", [
    (simple(), True), (simple(joins=[{"a": "side", "b": ["x", "y"]}]), True), (simple(joins=[{"a": "side"}]), False),
    (simple(sizes=[1]), False), (simple(parts=["side"]), False), (simple(cuts=[{"piece": 5}]), False), ([], False),
])
def test_which_broken_plans_can_be_edited(plan, tidy):
    assert can_edit(plan) == tidy
