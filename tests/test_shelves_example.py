"""Checks that the shelves example fits together."""

from html import unescape
from itertools import combinations

import pytest
import torch
from shelves import build

from woodtorch import Suitability, Table
from woodtorch.guides import make_cards
from woodtorch.instructions import instructions_html
from woodtorch.needs import Supplies, screws_needed
from woodtorch.project import CutStep


@pytest.fixture(scope="module")
def shelves():
    return build()


def penetration(a, b):
    """How far two solid parts overlap, in mm. Zero or less means they don't."""
    normals = [face.normal for part in (a, b) for face in part.faces.values()]
    sides = [
        [(f.corners.roll(-1, 0) - f.corners) for f in part.faces.values()] for part in (a, b)
    ]
    edges_a, edges_b = (torch.cat(s) for s in sides)
    crossed = torch.linalg.cross(edges_a[:, None], edges_b[None]).reshape(-1, 3)
    crossed = crossed[crossed.norm(dim=-1) > 1e-6]
    axes = torch.nn.functional.normalize(torch.cat([torch.stack(normals), crossed]), dim=-1)
    spans_a, spans_b = a.corners @ axes.T, b.corners @ axes.T
    overlap = torch.minimum(spans_a.amax(0), spans_b.amax(0)) - torch.maximum(
        spans_a.amin(0), spans_b.amin(0)
    )
    return overlap.min().item()


def test_parts_do_not_pass_through_each_other(shelves):
    for (name_a, a), (name_b, b) in combinations(shelves.parts.items(), 2):
        assert penetration(a, b) < 0.001, f"{name_a} overlaps {name_b}"


def test_overall_size(shelves):
    corners = torch.cat([part.corners for part in shelves.parts.values()])
    expected = torch.tensor([600.0, 250.0, 700.0], dtype=torch.float64)
    torch.testing.assert_close(corners.amin(0), torch.zeros_like(expected), atol=1e-6, rtol=0)
    torch.testing.assert_close(corners.amax(0), expected)


def test_every_joint_is_good(shelves):
    connections = [c for step in shelves.joins for c in step.connections]
    assert len(connections) == 16
    for connection in connections:
        assert connection.advice.worst is Suitability.GOOD, f"{connection.a}: {connection.advice}"


@pytest.fixture(scope="module")
def cards(shelves):
    return [card for _, card in make_cards(shelves)]


def test_pieces_are_cut_just_before_they_are_needed(shelves):
    names = [
        step.name if isinstance(step, CutStep) else "join" for _, step in shelves.build_order()
    ]
    assert names == [
        "upright leg", "lower rail", "top block", "join",
        None, "sloping leg", "join",
        "lower shelf", "join",
        "upper rail", "join",
        "upper shelf", "join",
    ]


def test_every_operation_follows_its_pattern(cards):
    cut = ["Measure", "Draw", "Hold it", "Saw"]
    screw = ["Drill", "Screw"]
    for card in cards:
        names = [action.name for action in card.actions]
        if card.title.startswith("Join"):
            glue = ["Glue", "Press", "Clamp"] if "Glue" in names else []
            expected = ["Line up", "Mark", *glue, *screw]
        else:
            expected = cut
        assert names == [*expected, *(["Repeat"] if card.badge else []), "Check"], card.title


def test_measurements_are_given_from_edges_you_can_reach(cards):
    captions = {a.name: a.caption for a in cards[3].actions}
    assert "B is 140 mm from the bottom" in captions["Line up"]
    assert "160 mm from the bottom end and 20 mm from the front edge" in captions["Mark"]


def test_tight_spaces_are_noticed(cards):
    screwing = next(a for a in cards[-1].actions if a.name == "Screw")
    assert "Only 230 mm of space above" in screwing.caption


def test_big_work_goes_on_the_floor(cards):
    assert cards[3].place == "On the folding workbench"
    assert cards[-1].place == "On the floor"


def test_a_table_needs_clamps():
    cards = [card for _, card in make_cards(build(bench=Table()))]
    assert cards[0].place == "On the sturdy table"
    assert "F-clamp" in [tool.name for tool in cards[0].tools]


def test_the_front_of_the_booklet(shelves):
    """Everyday tools are listed once, and wood by what the person calls it."""
    have = Supplies({"batten 1"}, {(4, 35): 5})
    page = instructions_html(shelves, {"batten 1": "1x2", "batten 2": "1x2"}, have)
    front, *steps = unescape(page).split('<section class="step"')
    taken, bought = front.split("Take from your workshop")[1].split("Your tools")[0].split("What to buy")
    assert all("1× pine board</b><p><i>1x2</i></p>" in part for part in (taken, bought))
    assert "5× wood screw" in taken and f"{screws_needed(shelves)[4, 35] - 5}× wood screw" in bought
    assert "wood glue" in taken and "wood glue" not in bought
    beside_you, also_needed = front.split("Keep these beside you")[1].split("You'll also need")
    for name in ("tape measure", "pencil", "try square", "ruler"):
        assert f"<b>{name}</b>" in beside_you
        assert f"<b>{name}</b>" not in also_needed
        assert not any(f"</svg>{name}</div>" in step for step in steps)
    assert "<b>tenon saw</b>" in also_needed
    assert "</svg>tenon saw</div>" in steps[0]
