"""Checks which tools a project needs, and what happens without them."""

import json

import pytest

import tall_shelves
from woodtorch import (
    BandSaw, Board, FoldingWorkbench, Glue, Project, Screw, Table, TenonSaw, Toolbox, build_project, instructions_html,
    missing_tools, rotation,
)
from woodtorch.guides import CutGuide, Workshop, make_cards
from woodtorch.needs import tools_needed
from woodtorch_studio import EXAMPLE

NAMES = {
    "tenon saw": "saw", "folding workbench": "bench", "sturdy table": "bench", "tape measure": "tape",
    "pencil": "pencil", "try square": "square", "ruler": "ruler", "F-clamp": "clamp", "drill": "drill",
    "screwdriver": "screwdriver", "wood glue": "glue",
}


def block(toolbox=None, *, glue=True, screw=True, width=90, angle=90.0, saw=TenonSaw(0.5)):
    """Two short pieces, one lying on the other."""
    project = Project("Block", toolbox)
    board = project.add_stock("board", Board(1000, width, 20, "pine"))
    piece, _ = project.cut(saw, board, 200, angle, name="piece")
    other, _ = project.cut(saw, project.add_stock("other board", Board(1000, width, 20, "pine")), 200, name="other")
    project.place("bottom", other, (0, 0, 0))
    project.place("top", piece, (0, 0, 20))
    project.join(
        "top", "bottom", glue=Glue() if glue else None, screw=Screw(35, 4) if screw else None,
        at=[(60, width / 2, 20)] if screw else (),
    )
    return project


def used_in_cards(project):
    return {NAMES[tool.name] for _, card in make_cards(project) for tool in card.tools}


@pytest.mark.parametrize("project", [
    lambda: build_project(json.loads(EXAMPLE.read_text(encoding="utf-8"))),
    tall_shelves.build,
    lambda: block(),
    lambda: block(screw=False),
    lambda: block(glue=False),
    lambda: block(Toolbox(bench=Table())),
    lambda: block(width=210),  # Too wide for the folding bench to grip.
    lambda: block(width=230),  # Too wide for a try square as well.
    lambda: block(angle=70),
    lambda: block(Toolbox(square=None)),
    lambda: block(Toolbox(bench=Table(), clamp=None, other_benches=(FoldingWorkbench(),)), glue=False),
], ids=["shelves", "tall shelves", "both", "glue", "screws", "table", "wide", "wider", "sloping", "no square", "two benches"])
def test_the_rules_agree_with_the_instructions(project):
    project = project()
    assert tools_needed(project) == used_in_cards(project)


@pytest.mark.parametrize("job, options, words", [
    ("glue", {}, "some wood glue"), ("drill", {}, "a drill"), ("screwdriver", {}, "a screwdriver"),
    ("tape", {}, "a tape measure"), ("pencil", {}, "a pencil"), ("ruler", {"angle": 70}, "a ruler"),
    ("bench", {}, "a folding workbench or sturdy table"), ("clamp", {"width": 210, "glue": False}, "an F-clamp, 300 mm quick-release clamp or 450 mm quick-release clamp"),
    ("clamp", {}, "an F-clamp, 300 mm quick-release clamp or 450 mm quick-release clamp"),
])
def test_missing_tools_are_explained_and_stop_the_instructions(job, options, words):
    project = block(Toolbox(**{job: None}), **options)
    (missing,) = missing_tools(project)
    assert missing.job == job and f"This needs {words}, " in str(missing)
    with pytest.raises(ValueError, match=words):
        instructions_html(project)


def test_tools_that_are_not_needed_can_be_missing():
    assert not missing_tools(block(Toolbox(glue=None), glue=False))
    assert not missing_tools(block(Toolbox(drill=None, screwdriver=None, ruler=None), screw=False))
    assert not missing_tools(block(Toolbox(clamp=None), glue=False))  # Only glue has to be clamped.


def test_a_ruler_can_do_the_work_of_a_try_square():
    project = block(Toolbox(square=None))
    assert not missing_tools(project)
    draw = CutGuide(Workshop(project), project.cuts[0]).prepare()[1]
    assert [tool.name for tool in draw.tools] == ["ruler", "pencil"]
    (missing,) = missing_tools(block(Toolbox(square=None, ruler=None)))
    assert missing.tools == ("try square", "ruler")
    (missing,) = missing_tools(block(Toolbox(square=None, ruler=None), angle=70))
    assert missing.tools == ("ruler",)


def test_instructions_never_explain_a_machine_as_a_hand_saw():
    with pytest.raises(ValueError, match="can't explain how to use a band saw yet.*TenonSaw instead"):
        instructions_html(block(saw=BandSaw(1)))


# More than one bench.


def panel(length, width, toolbox):
    """Boards side by side, held together by two battens on top."""
    project, saw, count = Project("Panel", toolbox), TenonSaw(0.5), width // 150
    boards = project.add_stock("boards", Board((length + 5) * count + 50, 150, 20, "pine"))
    battens = project.add_stock("battens", Board((width + 5) * 2 + 50, 40, 20, "pine"))
    board, _ = project.cut(saw, boards, length, name="board", times=count)
    batten, _ = project.cut(saw, battens, width, name="batten", times=2)
    names = [f"board {i}" for i in range(count)]
    for i, name in enumerate(names):
        project.place(name, board, (0, 150 * i, 0))
    for name, x in (("first batten", 140), ("second batten", length - 100)):
        project.place(name, batten, (x, 0, 20), rotation("z", 90))
        project.join(name, names, screw=Screw(35, 4), at=[(x - 20, 150 * i + 75, 20) for i in range(count)])
    return project


def places(project):
    return [card.place for _, card in make_cards(project)]


def test_a_second_bench_holds_up_the_end_of_a_long_board():
    two = Toolbox(other_benches=(FoldingWorkbench(),))
    (_, batten), (_, board), *_ = make_cards(panel(700, 750, two))
    hold = board.actions[2]
    assert "Rest the far end on your other bench" in hold.caption
    assert hold.tools == two.benches and [tool for tool in board.tools if tool in two.benches] == list(two.benches)
    assert "other bench" not in batten.actions[2].caption  # This board is short.


def test_wide_and_long_work_goes_across_two_benches():
    one, two = Toolbox(), Toolbox(other_benches=(FoldingWorkbench(),))
    assert places(panel(1500, 300, one))[2:] == ["On the floor", "On the floor"]
    assert places(panel(1500, 300, two))[2:] == ["Across two folding workbenches"] * 2
    # Loose boards in the middle would fall between the benches, until they are joined.
    assert places(panel(700, 750, two))[2:] == ["On the floor", "Across two folding workbenches"]


def test_benches_of_different_heights_are_not_used_together():
    mixed = Toolbox(other_benches=(Table(),))
    cards = [card for _, card in make_cards(panel(700, 750, mixed))]
    assert not any("other bench" in action.caption for card in cards for action in card.actions)
    # But each step still uses the one that suits it.
    assert [card.place for card in cards] == ["On the folding workbench"] * 2 + ["On the sturdy table"] * 2


def test_a_bench_that_grips_does_away_with_clamps():
    folding, table = FoldingWorkbench(), Table()
    assert block(Toolbox(bench=table, other_benches=(folding,))).cuts[0].hold.bench is table
    assert block(Toolbox(bench=table, clamp=None, other_benches=(folding,)), glue=False).cuts[0].hold.bench is folding
    assert [one.job for one in missing_tools(block(Toolbox(bench=table, clamp=None)))] == ["clamp"]


def test_owned_jobs_can_be_given():
    assert [one.job for one in missing_tools(block(), {"bench", "tape", "pencil", "square", "glue", "drill"})] == [
        "saw", "clamp", "screwdriver",
    ]
