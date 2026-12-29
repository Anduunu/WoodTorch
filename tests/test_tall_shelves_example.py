"""Checks that the tall shelves example fits together, and that its instructions stay short."""

import re

import pytest
from tall_shelves import build

from woodtorch import Suitability, clashes, instructions_html
from woodtorch.guides import make_cards


@pytest.fixture(scope="module")
def shelves():
    return build()


@pytest.fixture(scope="module")
def cards(shelves):
    return [card for _, card in make_cards(shelves)]


def test_it_fits_together(shelves):
    assert len(shelves.parts) == 17
    assert not clashes(shelves.parts, tolerance=0.001, among_parts=True)
    connections = [c for step in shelves.joins for c in step.connections]
    assert len(connections) == 20
    assert all(c.advice.worst is Suitability.GOOD for c in connections)
    assert shelves.tips() == []


def test_more_shelves_do_not_make_more_steps(cards):
    assert [(card.title, card.badge) for card in cards] == [
        ("Cut side (A)", "x2"),
        ("Cut batten (B)", "x10"),
        ("Join side (A) to batten (B)", "x10, mirrored"),
        ("Cut shelf (C)", "x5"),
        ("Join shelf (C) to left batten (B) and right batten (B)", "x5"),
    ]
    fewer = make_cards(build(shelves=3))
    assert [card.title for _, card in fewer] == [card.title for card in cards]


def test_repeats_say_what_changes(cards):
    said = [[action.caption for action in card.actions if action.name == "Repeat"] for card in cards]
    assert said == [
        ["Cut A from the other board too."],
        ["Cut B until you have 10. Always measure from the new end."],
        [
            "Do the same with the other 4, sliding each one under A. Each one goes 340 mm nearer the top than the last.",
            "Do it all again for the right side. It is a mirror image, so look carefully.",
        ],
        ["Cut C until you have 5. Always measure from the new end. When a board is too short, start the next."],
        ["Do the same with the other 4. Work from the bottom to the top."],
    ]


def test_everything_is_fetched_once(cards):
    assert {need.label: need.count for need in cards[2].needs} == {"side": 2, "batten": 10, "screw 4 x 45 mm": 20}
    assert {need.label: need.count for need in cards[3].needs} == {"shelf board 3 and 4": 2}
    assert {need.label: need.count for need in cards[4].needs} == {"shelf": 5, "screw 4 x 40 mm": 20}


def test_both_ends_are_clamped_at_once(cards):
    assert [len(card.clamps) for card in cards] == [0, 0, 1, 0, 2]
    clamp = next(action for action in cards[4].actions if action.name == "Clamp")
    assert clamp.caption.startswith("Clamp both joints, so that nothing can slide.")


def test_the_plan_has_one_picture_for_each_kind_of_join():
    page = instructions_html(build(shelves=2))  # Fewer to draw, but the same steps.
    assert page.count('<a class="stage') == 2
    assert len(re.findall(r'<section class="step"', page)) == 5
