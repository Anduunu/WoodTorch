"""Checks where each tool goes in the picture of a workshop."""

import pytest
import torch

from woodtorch import tools as t
from woodtorch.workshop import workshop_items, workshop_picture

BENCHES = [t.FoldingWorkbench(), t.Table()]
WALL = [t.TenonSaw(0.5), t.Pencil(), t.TrySquare(), t.Ruler(), t.Clamp(), t.Drill(), t.Screwdriver()]
SMALL = [t.TapeMeasure(), t.GlueBottle()]


def boxes(tools):
    """The corners of everything that isn't the room, a board or a peg."""
    found = []
    for item in workshop_items(tools):
        low, high = item.mesh.bounds
        is_peg = torch.allclose(high - low, torch.tensor([10.0, 34.0, 10.0], dtype=torch.float64), atol=0.1)
        if item.look == "paper" and item.mesh.triangles.shape[0] > 11 and not is_peg and high[1] < 0:
            found.append((low, high))
    return found


@pytest.mark.parametrize("tools", [
    BENCHES + WALL + SMALL, [t.FoldingWorkbench(), t.FoldingWorkbench(), t.Drill()], WALL + SMALL, BENCHES, (WALL + SMALL) * 6 + BENCHES, [t.GlueBottle()],
], ids=["all", "two alike", "no bench", "benches", "many", "one"])
def test_every_tool_is_drawn_and_none_overlap(tools):
    placed = boxes(tools)
    assert len(placed) == len(tools)
    for i, (low, high) in enumerate(placed):
        for other_low, other_high in placed[i + 1:]:
            assert not ((low < other_high - 0.01) & (other_low < high - 0.01)).all()


def test_things_go_where_they_are_kept():
    placed = boxes([*BENCHES, t.Drill(), t.GlueBottle()])
    on_floor = [low[2].item() for low, _ in placed]
    assert on_floor[:2] == pytest.approx([0, 0], abs=1e-6)
    glue, drill = sorted(placed[2:], key=lambda box: box[0][2])
    assert glue[0][2].item() == pytest.approx(740)  # The height of the table.
    assert drill[0][2] > glue[1][2] and drill[1][1].item() == pytest.approx(-22)


def test_an_empty_workshop_can_be_drawn():
    assert workshop_picture([], 200, 130).startswith(b"\x89PNG")
