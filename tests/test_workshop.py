"""Checks where each thing goes in a workshop."""

import pytest
import torch

from woodtorch import Board, Box, Room, Space
from woodtorch import tools as t
from woodtorch.workshop import (
    SHELF, arrange, in_the_way, screws_at_rest, screws_thing, tool_at_rest, tool_thing, wood_at_rest, wood_thing,
    workshop_picture,
)

BENCHES = [t.FoldingWorkbench(), t.Table()]
MACHINES = [t.BandSaw(1.0)]
WALL = [t.TenonSaw(0.5), t.Pencil(), t.TrySquare(), t.Ruler(), t.Clamp(), t.Drill(), t.Screwdriver()]
SMALL = [t.TapeMeasure(), t.GlueBottle()]
ROOM = Room(2600, 1800, 2500, 200)
BATTEN, PLANK = Board(1800, 38, 19, "pine"), Board(2400, 184, 19, "pine")


def things(tools):
    return {f"{tool.name} {i}": tool_thing(tool) for i, tool in enumerate(tools)}


@pytest.fixture
def full():
    return {
        **things(BENCHES + WALL + SMALL), "battens": wood_thing(BATTEN, 10, 2500), "planks": wood_thing(PLANK, 3, 2500),
        "screws": screws_thing(40),
    }


@pytest.mark.parametrize("tools", [
    BENCHES + MACHINES + WALL + SMALL, [t.FoldingWorkbench(), t.FoldingWorkbench(), t.Drill()], WALL + SMALL, WALL * 4 + BENCHES, [t.GlueBottle()],
], ids=["all", "two alike", "no bench", "many", "one"])
def test_everything_has_its_own_place(tools):
    found = things(tools)
    spots = arrange(ROOM, found)
    assert (SHELF in spots) == (tools in (WALL + SMALL, [t.GlueBottle()]) or not any(tool.kept == "floor" for tool in tools))
    spots.pop(SHELF, None)
    assert set(spots) == set(found) and not any(in_the_way(key, found, spots) for key in found)


def test_things_go_where_they_are_kept(full):
    spots = arrange(ROOM, full)
    on = {key: spot.place["on"] for key, spot in spots.items()}
    assert on["sturdy table 1"] == "floor" and on["battens"] == on["planks"] == "right" and on["drill 7"] == "back"
    glue = spots["wood glue 10"]
    assert glue.place["bench"] == "sturdy table 1" and glue.z == pytest.approx(740)  # The height of the table.
    assert not any(in_the_way(key, full, spots) for key in full)


def test_saved_places_stay_the_same_when_something_else_moves(full):
    places = {key: spot.place for key, spot in arrange(ROOM, full).items()}
    assert {key: spot.place for key, spot in arrange(ROOM, full, places).items()} == places
    del places["folding workbench 0"]
    after = arrange(ROOM, full, {**places, "drill 7": {"on": "right", "from_corner": 1200, "up": 900}})
    assert {key: after[key].place for key in places if key != "drill 7"} == {k: p for k, p in places.items() if k != "drill 7"}
    assert (after["drill 7"].x, after["drill 7"].y, after["drill 7"].z, after["drill 7"].turn) == (2600, 600, 900, -90)


def test_small_things_move_with_their_bench(full):
    table = {"on": "floor", "x": 1200, "y": 900, "turn": 0}
    glue = {"on": "top", "bench": "sturdy table 1", "x": 500, "y": 200, "turn": 0}
    spots = arrange(ROOM, full, {"sturdy table 1": table, "wood glue 10": glue})
    assert (spots["wood glue 10"].x, spots["wood glue 10"].y) == pytest.approx((1700, 1100))
    spots = arrange(ROOM, full, {"sturdy table 1": {**table, "turn": 90}, "wood glue 10": glue})
    assert (spots["wood glue 10"].x, spots["wood glue 10"].y) == pytest.approx((1000, 1400))


def test_places_that_no_longer_fit_are_corrected(full):
    far = {"on": "floor", "x": 9000, "y": -50, "turn": 0}
    spot = arrange(ROOM, full, {"sturdy table 1": far})["sturdy table 1"]
    assert (spot.x, spot.y) == pytest.approx((1900, 350))
    # Its bench has been taken out, and a table can't hang on a wall.
    lost = {"wood glue 10": {"on": "top", "bench": "gone", "x": 0, "y": 0, "turn": 0}, "sturdy table 1": {"on": "back", "from_corner": 0, "up": 0}}
    spots = arrange(ROOM, full, lost)
    assert spots["wood glue 10"].place["bench"] == "sturdy table 1" and spots["sturdy table 1"].place["on"] == "floor"


def test_tools_are_not_hung_over_a_window_or_a_cupboard():
    drill, cupboard = {"drill": tool_thing(t.Drill())}, Box(1000, 500, 2500, (0, 1300, 0)).solid
    window = Space("back", from_corner=0, up=1400, width=1000, height=600, depth=200)
    spot = arrange(Room(2600, 1800, 2500, 200, [window]), drill, shapes=[cupboard])["drill"]
    assert 1000 < spot.x < 1600


def test_wood_leans_on_the_wall_if_it_fits_under_the_ceiling():
    for board, count, tall in ((BATTEN, 10, True), (PLANK, 3, True), (Board(3600, 90, 38, "pine"), 2, False), (BATTEN, 500, True)):
        boards = torch.stack(wood_at_rest(board, count, 2500))
        low, high = boards.reshape(-1, 3).amin(0), boards.reshape(-1, 3).amax(0)
        assert len(boards) == min(count, 24)
        assert low[2].item() == pytest.approx(0, abs=1e-6) and high[1].item() == pytest.approx(0, abs=1e-6)
        assert ((high - low)[2] > board.length * 0.99).item() == tall
        lengths = (boards[:, 1] - boards[:, 0]).norm(dim=-1)
        torch.testing.assert_close(lengths, torch.full_like(lengths, board.length.item()))
    top = torch.stack(wood_at_rest(BATTEN, 1, 2500)).reshape(-1, 3)
    assert top[top[:, 2] > 1700][:, 1].max() > top[top[:, 2] < 100][:, 1].max()  # The top is what touches the wall.


def test_things_at_rest_start_from_the_middle_of_their_bottom_or_back():
    for tool in BENCHES + MACHINES + WALL + SMALL:
        low, high = tool_at_rest(tool).bounds
        assert low[2].item() == pytest.approx(0, abs=1e-6)
        if tool.kept == "wall":
            assert -5 < high[1].item() <= 0.01
        else:
            assert (low + high)[:2].abs().max().item() < 1e-6
    assert len(screws_at_rest(40, 4, 20).triangles) > len(screws_at_rest(40, 4, 0).triangles)


def test_an_empty_workshop_can_be_drawn():
    assert workshop_picture([], width=200, height=130).startswith(b"\x89PNG")
