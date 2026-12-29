import re
import pytest
import torch

from woodtorch import (
    Board, Glue, PlacedBoard, Project, Screw, Suitability, TenonSaw, instructions_html, rotation,
)
from woodtorch.connections import Advice, combine_glue_and_screws


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def small_project():
    """A shelf lying across two short rails."""
    project = Project("Test <shelf>")
    saw = TenonSaw(0.5)
    batten = project.add_stock("batten", Board(1000, 40, 20, "pine"))
    rail, _ = project.cut(saw, batten, at=200, name="rail", times=2)
    board = project.add_stock("board", Board(800, 200, 20, "pine"))
    shelf, _ = project.cut(saw, board, at=600, name="shelf")
    project.place("shelf", shelf, (0, 0, 40))
    with project.mirrored("left", "right", at=300):
        project.place("left rail", rail, (0, 0, 0), rotation("z", 90) @ rotation("x", 90))
        project.join("shelf", "left rail", glue=Glue(), screw=Screw(50, 4), at=[(10, 100, 40)])
    return project


@pytest.mark.parametrize("axis, index", [("x", 0), ("y", 1), ("z", 2)])
def test_mirrored_board_is_a_true_reflection(axis, index):
    turn = rotation("z", 30) @ rotation("y", 50)
    part = PlacedBoard(Board(300, 40, 20, "pine", end_angle=60), (5, 6, 7), turn)
    mirrored = part.mirrored(axis, at=100)
    expected = part.corners.clone()
    expected[:, index] = 200 - expected[:, index]
    swapped = expected[[4, 5, 6, 7, 0, 1, 2, 3]]  # Turned over, so top and bottom swap.
    torch.testing.assert_close(mirrored.corners, swapped)
    torch.testing.assert_close(mirrored.mirrored(axis, at=100).corners, part.corners)


def test_mirroring_supports_batches_and_gradients():
    board = Board(30, 4, 2, "pine")
    ats = f64([10.0, 20.0])
    batch = PlacedBoard(board, (1, 2, 3)).mirrored("x", ats).corners
    for i in range(2):
        single = PlacedBoard(board, (1, 2, 3)).mirrored("x", ats[i]).corners
        torch.testing.assert_close(batch[i], single)

    def corners(x, at, thickness):
        return PlacedBoard(Board(30, 4, thickness, "pine"), (x, 2, 3)).mirrored("x", at).corners

    assert torch.autograd.gradcheck(corners, tuple(f64(v).requires_grad_() for v in (1.0, 9.0, 2.0)))


def test_repeated_cuts_use_up_the_board():
    project = Project("test")
    board = project.add_stock("board", Board(1000, 40, 20, "pine"))
    piece, rest = project.cut(TenonSaw(0.5), board, at=200, name="leg", times=3)
    assert piece.length.item() == 200
    assert rest.length.item() == pytest.approx(1000 - 3 * 200.5)
    assert len(project.steps) == 1


def test_repeated_pieces_must_be_identical():
    project = Project("test")
    board = project.add_stock("board", Board(1000, 40, 20, "pine"))
    with pytest.raises(ValueError, match="Trim the end"):
        project.cut(TenonSaw(0.5), board, at=200, angle=60, name="leg", times=2)


def test_mirrored_block_makes_and_joins_both_sides():
    project = small_project()
    project.check()
    assert set(project.parts) == {"shelf", "left rail", "right rail"}
    (step,) = project.joins
    left, right = step.connections
    assert (left.b, right.b) == ("left rail", "right rail")
    assert [p.item() for p in right.screws[0].params[:3]] == [590, 100, 40]


def test_page_escapes_names():
    page = instructions_html(small_project())
    assert "Test &lt;shelf&gt;" in page
    assert "<shelf>" not in page


def test_every_step_can_be_reached_from_its_stage():
    page = instructions_html(small_project())
    steps = re.findall(r'<section class="step" id="(step-\d+)"', page)
    strips = re.findall(r'<nav class="strip".*?</nav>', page)
    assert re.findall(r'href="#(step-\d+)"', "".join(strips)) == steps
    assert page.count('<a class="stage') == len(strips) == len(small_project().joins)
    assert page.count('aria-label="The finished piece"') == 1


def test_the_same_project_gives_the_same_page():
    assert instructions_html(small_project()) == instructions_html(small_project())


def test_mistakes_are_explained():
    project = small_project()
    shelf = project.parts["shelf"].board
    with pytest.raises(ValueError, match="already a part"):
        project.place("shelf", shelf, (0, 0, 0))
    project.place("spare", shelf, (0, 0, 500))
    with pytest.raises(ValueError, match="don't touch"):
        project.join("shelf", "spare", glue=Glue())
    with pytest.raises(ValueError, match="cut 1 times but used 2"):
        instructions_html(project)
    with pytest.raises(ValueError, match="must start with"):
        with project.mirrored("left", "right", at=300):
            project.place("rail", shelf, (0, 0, 0))
    with pytest.raises(ValueError, match="add_stock"):
        project.cut(TenonSaw(0.5), Board(500, 40, 20, "pine"), at=100, name="leg")


def rated(*ratings):
    return Advice(torch.tensor(ratings), "Reason.", "Fix.")


@pytest.mark.parametrize("glue, screw, expected", [
    (2, 1, 2), (1, 2, 2), (2, 2, 2), (1, 1, 1), (2, 0, 0), (0, 2, 0),
])
def test_glue_and_screws_are_judged_together(glue, screw, expected):
    assert combine_glue_and_screws(rated(glue), [rated(2), rated(screw)]).worst == expected


def test_combined_ratings_support_batches():
    advice = combine_glue_and_screws(rated(2, 1, 2), [rated(1, 1, 0)])
    assert advice.rating.tolist() == [2, 1, 0]
    assert advice.worst is Suitability.UNSUITABLE


def test_longer_screw_is_not_suggested_when_it_would_come_out():
    lower = PlacedBoard(Board(600, 90, 20, "pine"))
    upper = PlacedBoard(Board(600, 90, 20, "pine"), (0, 0, 20))
    advice = Screw(35, 4).join(upper, "bottom", lower, "top", at=(300, 45, 20)).advice
    assert advice.worst is Suitability.WEAK
    assert "add glue" in advice.fix


def test_glue_cannot_be_spread_between_fixed_parts():
    saw, glue = TenonSaw(0.5), Glue()

    def project_with_two_rails():
        project = Project("test")
        for name, y in (("near", 0), ("far", 160)):
            board = project.add_stock(name, Board(500, 40, 20, "pine"))
            piece, _ = project.cut(saw, board, at=300, name=name)
            project.place(name, piece, (0, y, 0))
        for name, x in (("first", 0), ("second", 200)):
            board = project.add_stock(name, Board(500, 40, 20, "pine"))
            piece, _ = project.cut(saw, board, at=200, name=name)
            project.place(name, piece, (x + 40, 0, 20), rotation("z", 90))
        return project

    project = project_with_two_rails()
    project.join("first", ["near", "far"], glue=glue)
    project.join("second", ["near", "far"], glue=glue)
    project.check()

    project = project_with_two_rails()
    project.join("first", "near", glue=glue)
    project.join("first", "far", glue=glue)
    project.join("second", "near", glue=glue)
    with pytest.raises(ValueError, match="already held in place"):
        project.join("second", "far", glue=glue)


def test_screws_are_shared_out_between_parts():
    project = small_project()
    joints = project.joins[0].connections
    assert [len(c.screws) for c in joints] == [1, 1]
    with pytest.raises(ValueError, match="misses"):
        project.join("shelf", ["left rail", "right rail"], screw=Screw(50, 4), at=[(300, 100, 40)])
