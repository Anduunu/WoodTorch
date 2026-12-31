"""Wood must be held in two places while it is sawn."""

import pytest
import torch

from woodtorch import (
    Board, Clamp, Cut, FoldingWorkbench, Project, QuickClamp, Saw, Screw, Table, TenonSaw, Toolbox, missing_tools, rotation,
)
from woodtorch.clamping import Solid, all_inside
from woodtorch.guides import CutGuide, Workshop
from woodtorch.holding import Way, find_hold, ways_to_hold

TABLE = Way(Table(), (Clamp(), Clamp()))
JAWS = Way(FoldingWorkbench())
SMALL_BENCH = Way(FoldingWorkbench(), (Clamp(), Clamp()))
ACROSS = Cut("top", "start", 300)
ALONG = Cut("top", "reference_edge", 40)


def make_board(length=700, width=90, thickness=20, **changes):
    return Board(length, width, thickness, "pine", **changes)


@pytest.mark.parametrize("cut, board, way", [
    (ACROSS, make_board(), TABLE),
    (Cut("top", "start", 500), make_board(), TABLE),  # Held on the other side of the line.
    (Cut("top", "end", 200), make_board(), TABLE),
    (Cut("top", "start", 300, angle=60), make_board(), TABLE),
    (ALONG, make_board(600), TABLE),
    (Cut("top", "far_edge", 40), make_board(600), TABLE),
    (ALONG, make_board(350, end_angle=120), SMALL_BENCH),
])
def test_two_clamps_hold_one_side_and_miss_the_saw(cut, board, way):
    hold = find_hold(board, cut, way)
    first, second = (spot.point for spot in hold.spots)
    assert hold.clamps == way.clamps and (first - second).norm() > 26

    def beyond(point):
        """How far past the line a clamp is. Its sign says which side."""
        if cut.measured_from in ("reference_edge", "far_edge"):
            return point[1].item() - (cut.at if cut.measured_from == "reference_edge" else 90 - cut.at)
        slope = 1 / torch.tan(torch.deg2rad(torch.tensor(float(cut.angle), dtype=torch.float64))).item()
        near = cut.at if cut.measured_from == "start" else 700 - cut.at
        return point[0].item() - near - point[1].item() * slope

    sides = [beyond(point) for point in (first, second)]
    assert sides[0] * sides[1] > 0 and min(map(abs, sides)) > 13 + 5  # The pads miss the saw.
    for spot in hold.spots:
        # The bar goes down past the wood and the bench, so it can't go through either.
        bar = spot.point[:2] - spot.inwards[:2] * spot.clamp.reach
        wood = Solid.around(torch.stack([torch.stack([x, y, x * 0]) for x, y in torch.cartesian_prod(
            torch.tensor([0.0, 700.0 if board.length == 700 else 290.0]), torch.tensor([0.0, 90.0])).double()]))
        assert not all_inside(wood.outline, bar[None]).any()


@pytest.mark.parametrize("length, at, way, held", [
    (700, 300, JAWS, True), (376, 188, JAWS, False), (380, 190, JAWS, True),  # Two pegs need 189 mm.
    (100, 45, TABLE, False), (120, 60, TABLE, False), (120, 20, TABLE, True), (45, 40, TABLE, False),
])
def test_short_boards_have_nowhere_to_hold(length, at, way, held):
    assert (find_hold(make_board(length), Cut("top", "start", at), way) is not None) is held


def test_nothing_is_left_to_hold_below_a_cut_through_the_end():
    ways = ways_to_hold(Toolbox(bench=Table(), other_benches=(FoldingWorkbench(),)))
    assert not any(find_hold(make_board(60), Cut(*into, 10), way) for into in (("start", "bottom"), ("far_edge", "top")) for way in ways)


def test_jaws_are_no_use_for_a_cut_along_the_board():
    assert find_hold(make_board(600), ALONG, JAWS) is None


def test_a_batch_must_all_be_held():
    lengths = torch.tensor([700.0, 500.0], dtype=torch.float64)
    assert find_hold(make_board(lengths), Cut("top", "start", 100), TABLE)
    assert find_hold(make_board(torch.tensor([700.0, 120.0], dtype=torch.float64)), Cut("top", "start", 60), TABLE) is None


# In a project.


def corner(toolbox=None, *, length=700, at=300, times=1, saw=None):
    project, saw = Project("Corner", toolbox), saw or TenonSaw(0.5)
    rail, _ = project.cut(TenonSaw(0.5), project.add_stock("rail wood", make_board(700, 40, 40)), 300, name="rail")
    leg, _ = project.cut(saw, project.add_stock("leg wood", make_board(length, 40, 20)), at, name="leg", times=times)
    project.place("rail", rail, (0, 0, 0))
    project.place("leg", leg, (40, 0, 40), rotation("z", 90))
    project.join("leg", "rail", screw=Screw(50, 4), at=[(20, 20, 40)])
    return project


def test_a_project_refuses_wood_that_nothing_can_hold():
    with pytest.raises(ValueError, match="too little wood to hold.*two places.*longer board"):
        corner(length=45, at=40)


def test_the_last_of_a_board_can_be_too_short_to_hold():
    with pytest.raises(ValueError, match="enough wood for 3 of these 5 pieces.*too short to hold"):
        corner(length=262, at=50, times=5)


def test_one_way_must_do_for_every_cut_in_a_step():
    # The jaws could hold the first, but not the last, so clamps are used for them all.
    assert not corner(length=700, at=100).cuts[1].clamps
    assert len(corner(length=700, at=100, times=6).cuts[1].clamps) == 2


def test_one_clamp_is_not_enough_on_a_table():
    (missing,) = missing_tools(corner(Toolbox(bench=Table(), clamp=Clamp(count=1))))
    assert "another F-clamp" in str(missing) and "held in two places while you saw" in str(missing)
    assert not missing_tools(corner(Toolbox(clamp=Clamp(count=1))))  # The folding bench's jaws are enough.
    one_of_each = Toolbox(bench=Table(), clamp=Clamp(count=1), other_clamps=(QuickClamp(count=1),))
    assert not missing_tools(corner(one_of_each)) and len(set(corner(one_of_each).cuts[0].clamps)) == 2


def test_a_clamp_that_is_too_small_is_explained():
    (missing,) = missing_tools(corner(Toolbox(bench=Table(), clamp=QuickClamp(opens=30))))
    assert "no clamp that you have can hold the wood while you saw it" in str(missing)


def test_the_instructions_show_the_same_hold():
    project = corner(Toolbox(bench=Table()))
    guide = CutGuide(Workshop(project), project.cuts[1])
    hold = guide.perform()[0]
    assert guide.clamps() == project.cuts[1].hold.clamps and len(guide.clamps()) == 2
    assert hold.caption.startswith("Clamp the wood in two places")


def test_machines_that_the_wood_moves_through_are_refused_for_now():
    class Machine(Saw):
        name, wood_moves, cad = "test machine", True, TenonSaw.cad

    with pytest.raises(ValueError, match="can't use a test machine yet.*wood moves"):
        corner(saw=Machine(2))
