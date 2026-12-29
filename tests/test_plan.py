import pytest
import torch

from woodtorch import TenonSaw, build_project, evaluate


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
    assert project.cuts[0].offcut.length == 1000 - 150 - 2


@pytest.mark.parametrize("changes, message", [
    ({"cuts": [{"board": "log", "piece": "side", "length": 5}]}, r"Cut 1: There is no board called 'log'"),
    ({"cuts": [{"board": "plank", "piece": "side", "length": 5000}]}, "Cut 1: Cut must pass"),
    ({"parts": [{"name": "x", "piece": "y", "position": [0, 0, 0]}]}, r"Part 1 \(x\): No cut makes"),
    ({"parts": [{"name": "x", "piece": "side", "position": [0, 0]}]}, "three numbers"),
    ({"parts": [{"name": "x", "piece": "side", "position": [0, 0, 0], "mirrored": True}]}, "no mirror"),
    ({"boards": [{"name": "plank", "long": 3}]}, "unknown field 'long'"),
    ({"joins": [{"a": "side", "b": "side", "glue": True}]}, "Join 1"),
    ({"sizes": {"2bad": 1}}, "can't be the name"),
])
def test_mistakes_say_where_they_are(changes, message):
    with pytest.raises(ValueError, match=message):
        build_project(simple(**changes))
