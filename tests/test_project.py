import re
import pytest
import torch

from woodtorch import (
    Board, Glue, PlacedBoard, Project, Screw, Suitability, TenonSaw, instructions_html, rotation,
)
from woodtorch.connections import Advice, combine_glue_and_screws
from woodtorch.guides import make_cards
from woodtorch.project import CutStep, name_together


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


def test_matching_pieces_can_come_from_several_boards():
    project, saw = Project("test"), TenonSaw(0.5)
    boards = project.add_stock("plank", Board(1000, 40, 20, "pine"), count=4)
    assert list(project.stock) == ["plank 1", "plank 2", "plank 3", "plank 4"]
    piece, left = project.cut(saw, boards, at=400, name="shelf", times=5)
    (step,) = project.steps
    assert [source.times for source in step.sources] == [2, 2, 1]
    assert (step.times, step.stock) == (5, "plank 1 to 3")
    assert [board.length.item() for board in left] == pytest.approx([199, 199, 599.5, 1000])
    assert all(board.length == 1000 for board in boards)
    # Every bit of wood is accounted for, including the sawdust.
    used = 5 * (piece.volume + 0.5 * 40 * 20)
    torch.testing.assert_close(sum(b.volume for b in left) + used, sum(b.volume for b in boards))
    # The next cut uses the first board that it fits on.
    project.cut(saw, left, at=500, name="end")
    assert project.cuts[-1].stock == "plank 3"


def test_cutting_several_boards_supports_batches_and_gradients():
    def leftovers(length, at, kerf):
        project = Project("test")
        boards = project.add_stock("plank", Board(length, 40, 20, "pine"), count=2)
        return torch.stack([b.length for b in project.cut(TenonSaw(kerf), boards, at=at, name="a", times=3)[1]])

    lengths = f64([1000.0, 1100.0])
    batch = leftovers(lengths, 400.0, 0.5)
    for i in range(2):
        torch.testing.assert_close(batch[:, i], leftovers(lengths[i], 400.0, 0.5))
    assert torch.autograd.gradcheck(leftovers, tuple(f64(v).requires_grad_() for v in (1000.0, 400.0, 0.5)))


def test_every_board_in_a_list_is_trimmed():
    project = Project("test")
    boards = project.add_stock("plank", Board(1000, 40, 20, "pine"), count=2)
    _, left = project.cut(TenonSaw(0.5), boards, at=10, angle=60, name=None)
    assert [board.start_angle.item() for board in left] == [60, 60]
    piece, _ = project.cut(TenonSaw(0.5), left, at=600, angle=60, name="leg", times=2)
    assert piece.start_angle == piece.end_angle == 60


def test_boards_that_cannot_be_cut_together():
    project, saw = Project("test"), TenonSaw(0.5)
    boards = project.add_stock("plank", Board(1000, 40, 20, "pine"), count=2)
    with pytest.raises(ValueError, match="only enough wood for 4 of these 5 pieces"):
        project.cut(saw, boards, at=400, name="shelf", times=5)
    wide = project.add_stock("wide", Board(1000, 60, 20, "pine"))
    with pytest.raises(ValueError, match="same width"):
        project.cut(saw, [*boards, wide], at=400, name="shelf")
    oak = project.add_stock("oak", Board(1000, 40, 20, "white oak"))
    with pytest.raises(ValueError, match="same wood"):
        project.cut(saw, [*boards, oak], at=400, name="shelf")
    with pytest.raises(ValueError, match="at least one board"):
        project.add_stock("none", Board(1000, 40, 20, "pine"), count=0)
    assert not project.steps


@pytest.mark.parametrize("names, together", [
    (["plank"], "plank"), (["plank 1", "plank 2"], "plank 1 and 2"), (["plank 1", "plank 2", "plank 3"], "plank 1 to 3"),
    (["plank 5", "plank 1", "plank 2", "plank 3"], "plank 1 to 3 and 5"), (["side", "lid", "leg 2"], "side, lid and leg 2"),
])
def test_names_are_shortened(names, together):
    assert name_together(names) == together


def ladder(rungs=3, *, one_by_one=False):
    """Two rails with rungs across them, which are far enough apart to use two boards."""
    project, saw = Project("Ladder"), TenonSaw(0.5)
    rail, _ = project.cut(saw, project.add_stock("rail board", Board(2000, 40, 20, "pine")), at=900, name="rail", times=2)
    boards = project.add_stock("rung board", Board(700, 40, 20, "pine"), count=2)
    rung, _ = project.cut(saw, boards, at=300, name="rung", times=rungs)
    with project.mirrored("left", "right", at=150):
        project.place("left rail", rail, (40, 0, 0), rotation("y", -90) @ rotation("x", 90))
    details = {"glue": Glue(), "screw": Screw(35, 4)}
    if one_by_one:
        for i in range(rungs):
            project.place(f"rung {i + 1}", rung, (0, -20, 100 + 250 * i), rotation("x", 90))
            project.join(f"rung {i + 1}", ["left rail", "right rail"], at=[(x, -20, 120 + 250 * i) for x in (20, 280)], **details)
    else:
        with project.repeated(rungs, by=(0, 0, 250)):
            project.place("rung 1", rung, (0, -20, 100), rotation("x", 90))
            project.join("rung 1", ["left rail", "right rail"], at=[(x, -20, 120) for x in (20, 280)], **details)
    return project


def test_a_repeated_block_does_the_same_as_writing_out_each_one():
    short, long = ladder(), ladder(one_by_one=True)
    short.check()
    assert list(short.parts) == list(long.parts) == ["left rail", "right rail", "rung 1", "rung 2", "rung 3"]
    for name, part in long.parts.items():
        torch.testing.assert_close(short.parts[name].corners, part.corners)
    assert (len(short.joins), len(long.joins)) == (1, 3)
    pairs = [[c for join in project.joins for c in join.connections] for project in (short, long)]
    for one, other in zip(*pairs, strict=True):
        assert (one.a, one.b) == (other.a, other.b)
        for mine, theirs in zip(one.joints, other.joints, strict=True):
            torch.testing.assert_close(mine.params, theirs.params)


def test_repeating_and_mirroring_work_in_either_order():
    def rows(outer, inner):
        project = Project("test")
        board = project.add_stock("board", Board(3000, 40, 20, "pine"))
        peg, _ = project.cut(TenonSaw(0.5), board, at=100, name="peg", times=6)
        with outer(project), inner(project):
            project.place("left peg 1", peg, (0, 0, 0))
        return project.parts

    def mirror(project):
        return project.mirrored("left", "right", at=500)

    def repeat(project):
        return project.repeated(3, by=(120, 0, 0))

    one, other = rows(mirror, repeat), rows(repeat, mirror)
    assert set(one) == {f"{side} peg {i}" for side in ("left", "right") for i in (1, 2, 3)}
    for name, part in one.items():
        torch.testing.assert_close(part.corners, other[name].corners)
    # The right side is a mirror image of the whole row, so it goes the other way.
    assert one["right peg 1"].corners[:, 0].max() == 1000 and one["right peg 3"].corners[:, 0].max() == 760


def test_matching_pieces_are_cut_together_when_the_first_is_needed():
    names = [step.name if isinstance(step, CutStep) else "join" for _, step in ladder(one_by_one=True).build_order()]
    assert names == ["rung", "rail", "join", "join", "join"]


def test_repeated_joins_are_explained_once():
    *_, (_, card) = make_cards(ladder())
    assert (card.badge, card.title) == ("x3", "Join rung (A) to left rail (B) and right rail (B)")
    assert {need.label: need.count for need in card.needs} == {"rung": 3, "rail": 2, "screw 4 x 35 mm": 6}
    (repeat,) = [action.caption for action in card.actions if action.name == "Repeat"]
    assert repeat == "Do the same with the other 2. Each one goes 250 mm nearer the top than the last."


def test_repeated_blocks_explain_mistakes():
    project = ladder()
    rung = project.parts["rung 1"].board
    with pytest.raises(ValueError, match='must end with " 1"'), project.repeated(2, by=(0, 0, 9)):
        project.place("peg", rung, (0, 0, 0))
    with pytest.raises(ValueError, match="nothing is repeated"), project.repeated(2, by=(0, 0, 9)):
        project.join("left rail", "right rail", glue=Glue())
    with pytest.raises(ValueError, match="inside each other"), project.repeated(2, by=(0, 0, 9)):
        with project.repeated(2, by=(9, 0, 0)):
            pass
    with pytest.raises(ValueError, match="three numbers"), project.repeated(2, by=(0, 9)):
        pass
    with pytest.raises(ValueError, match="at least once"), project.repeated(0, by=(0, 0, 9)):
        pass


def test_tips_for_shorter_instructions():
    assert ladder().tips() == []
    project, saw = Project("test"), TenonSaw(0.5)
    boards = project.add_stock("plank", Board(1000, 40, 20, "pine"), count=4)
    for name in ("shelf 1", "shelf 2", "side"):
        _, boards = project.cut(saw, boards, at=700 if name == "side" else 600, name=name)
    alike, spare = project.tips()
    assert alike.startswith("shelf 1 and 2 are the same size but are cut separately")
    assert "Nothing is cut from plank 4" in spare


def test_mirrored_block_makes_and_joins_both_sides():
    project = small_project()
    project.check()
    assert set(project.parts) == {"shelf", "left rail", "right rail"}
    (step,) = project.joins
    left, right = step.connections
    assert (left.b, right.b) == ("left rail", "right rail")
    assert [p.item() for p in right.screws[0].params[:3]] == [590, 100, 40]


@pytest.fixture(scope="module")
def page():
    return instructions_html(small_project())


def test_page_escapes_names(page):
    assert "Test &lt;shelf&gt;" in page
    assert "<shelf>" not in page


def test_every_step_can_be_reached_from_its_stage(page):
    steps = re.findall(r'<section class="step" id="(step-\d+)"', page)
    strips = re.findall(r'<nav class="strip".*?</nav>', page)
    assert re.findall(r'href="#(step-\d+)"', "".join(strips)) == steps
    assert page.count('<a class="stage') == len(strips) == len(small_project().joins)
    assert page.count('aria-label="The finished piece"') == 1


def test_the_disclaimer_shows_before_anything_is_chosen(page):
    words = ["Before you start:", "nobody may have built this design yet", "follow your tools' manuals",
             "WoodTorch doesn't check strength or stability, so don't use it where a failure could hurt someone", "stop and ask someone experienced"]
    places = [page.index(each) for each in words]
    assert places == sorted(places)
    assert places[-1] < page.index('<nav class="plan"')  # Its pictures lead straight to the steps.


def test_the_same_project_gives_the_same_page(page):
    assert instructions_html(small_project()) == page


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
