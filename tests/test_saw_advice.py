"""Which cuts a saw can manage."""

import pytest
import torch

from woodtorch import BandSaw, Board, Cut, Practicality, Project, Saw, TenonSaw, rank_saws

SAW = TenonSaw(kerf=0.5)


def make_board(**changes):
    return Board(**{"length": 600, "width": 90, "thickness": 20, "wood": "pine", **changes})


@pytest.mark.parametrize("cut, changes, expected", [
    (Cut("top", "start", 300), {}, "GOOD"),
    (Cut("top", "start", 300, angle=60), {}, "GOOD"),
    (Cut("top", "start", 300), {"width": 400}, "GOOD"),  # Wide, but across the grain.
    (Cut("top", "reference_edge", 40), {"length": 150}, "GOOD"),
    (Cut("top", "reference_edge", 40), {"length": 151}, "HARD"),
    (Cut("top", "reference_edge", 40), {"length": 140, "end_angle": 60}, "HARD"),  # 192 mm at the far edge.
    (Cut("start", "bottom", 10), {"length": 70}, "GOOD"),
    (Cut("start", "bottom", 10), {"length": 71}, "IMPOSSIBLE"),
    (Cut("far_edge", "top", 10), {}, "IMPOSSIBLE"),
    (Cut("far_edge", "top", 10), {"width": 50}, "HARD"),
    (Cut("top", "start", 300), {"thickness": 71}, "IMPOSSIBLE"),
])
def test_ratings(cut, changes, expected):
    advice = SAW.advice(make_board(**changes), cut)
    assert advice.worst is Practicality[expected]
    assert bool(advice.fix) is (expected != "GOOD")


def test_advice_takes_a_distance_too():
    assert SAW.advice(make_board(), 300, 60).worst is Practicality.GOOD


def test_impossible_cuts_are_refused_and_say_what_to_do():
    with pytest.raises(ValueError, match="600 mm deep.*only go 70 mm deep.*stiff back.*Go in through"):
        SAW.cut(make_board(), Cut("start", "bottom", 10))


def test_hard_cuts_are_made_with_a_warning():
    cut = Cut("top", "reference_edge", 40)
    assert SAW.cut(make_board(), cut)[0].width.item() == 40
    assert str(SAW.advice(make_board(), cut)).startswith("Hard: This cut goes 600 mm along the grain")


def test_limits_come_from_the_saw():
    cut = Cut("top", "reference_edge", 40)
    assert TenonSaw(0.5, blade_length=250).max_along_grain.item() == 125
    assert TenonSaw(0.5, max_along_grain=600).advice(make_board(), cut).worst is Practicality.GOOD
    assert TenonSaw(0.5, max_depth=15).advice(make_board(), cut).worst is Practicality.IMPOSSIBLE


def test_a_batch_is_rated_one_at_a_time():
    boards = make_board(length=torch.tensor([60.0, 100.0, 600.0], dtype=torch.float64))
    assert SAW.advice(boards, Cut("top", "reference_edge", 40)).rating.tolist() == [2, 2, 1]
    assert SAW.advice(boards, Cut("start", "bottom", 10)).rating.tolist() == [2, 0, 0]


def test_a_project_passes_on_the_reason():
    project = Project("Test")
    post = project.add_stock("post", make_board(thickness=90))
    with pytest.raises(ValueError, match="90 mm deep"):
        project.cut(SAW, post, 300, name="leg")
    assert not project.steps


@pytest.mark.parametrize("size", ["blade_length", "max_depth", "max_along_grain"])
@pytest.mark.parametrize("value", [0, -1, float("nan")])
def test_invalid_sizes_are_rejected(size, value):
    with pytest.raises(ValueError, match="must be positive"):
        TenonSaw(0.5, **{size: value})


# The band saw's fence can run along any side of the board that is parallel to the cut.


@pytest.mark.parametrize("cut, changes, words", [
    (Cut("top", "reference_edge", 40), {}, None),
    (Cut("top", "reference_edge", 40), {"length": 2400, "end_angle": 60}, None),  # Long, with a sloping end.
    (Cut("far_edge", "bottom", 10), {"width": 150}, None),
    (Cut("far_edge", "bottom", 10), {"width": 151}, "too thick"),
    (Cut("start", "bottom", 10), {}, "too thick"),
    (Cut("top", "end", 200), {}, None),
    (Cut("top", "reference_edge", 310), {"width": 700}, "too far from the edge.*nearer to an edge"),
    (Cut("top", "end", 100, angle=60), {}, "isn't parallel"),
])
def test_band_saw_directions(cut, changes, words):
    saw, board = BandSaw(1), make_board(**changes)
    if words is None:
        assert saw.advice(board, cut).worst is Practicality.GOOD
        assert len(saw.cut(board, cut)) == 2
    else:
        assert saw.advice(board, cut).worst is Practicality.IMPOSSIBLE
        with pytest.raises(ValueError, match=words):
            saw.cut(board, cut)


# Choosing between saws.

BAND = BandSaw(1)


@pytest.mark.parametrize("cut, changes, expected", [
    (Cut("top", "start", 200), {}, [SAW, BAND]),
    (Cut("top", "reference_edge", 40), {}, [BAND, SAW]),
    (Cut("top", "reference_edge", 40), {"length": 120}, [BAND, SAW]),  # Both suit this, but one is easier.
    (Cut("far_edge", "bottom", 10), {}, [BAND]),
    (Cut("top", "start", 200), {"thickness": 100}, [BAND]),
    (Cut("top", "start", 1000), {"length": 2000}, [SAW]),  # Out of the fence's reach.
    (Cut("start", "bottom", 10), {}, []),
])
@pytest.mark.parametrize("saws", [[SAW, BAND], [BAND, SAW]])
def test_the_easiest_saw_comes_first(saws, cut, changes, expected):
    board = make_board(**changes)
    assert [saw for saw, _ in rank_saws(saws, board, cut)] == expected
    assert all(advice.worst is saw.advice(board, cut).worst for saw, advice in rank_saws(saws, board, cut))


def test_saws_that_are_as_easy_stay_in_order():
    other = TenonSaw(0.8)
    for saws in ([SAW, other], [other, SAW]):
        assert [saw for saw, _ in rank_saws(saws, make_board(), Cut("top", "start", 200))] == saws


def test_a_saw_that_finds_a_cut_hard_is_never_first():
    class Keen(TenonSaw):
        convenience = {"across": 3, "along": 3, "through": 3}

    keen = Keen(0.5)
    assert keen.advice(make_board(), Cut("top", "reference_edge", 40)).worst is Practicality.HARD
    assert rank_saws([keen, BAND], make_board(), Cut("top", "reference_edge", 40))[0][0] is BAND


@pytest.mark.parametrize("scores", [
    None, {}, {"across": 3}, {"across": 3, "along": 1, "through": 1, "up": 1},
    {"across": 4, "along": 1, "through": 1}, {"across": 0, "along": 1, "through": 1},
])
def test_a_new_kind_of_saw_must_score_every_direction(scores):
    with pytest.raises(TypeError, match="MitreSaw must say how convenient it is for each direction"):
        type("MitreSaw", (Saw,), {} if scores is None else {"convenience": scores})


def test_a_brand_of_saw_keeps_the_scores_of_its_kind():
    class Brand(TenonSaw):
        name = "brand's tenon saw"

    assert Brand.convenience == TenonSaw.convenience


def test_directions():
    assert {Cut("top", face, 10).direction for face in ("start", "end", "reference_edge", "far_edge")} == {"across", "along"}
    assert {Cut("start", face, 10).direction for face in ("top", "bottom")} == {"through"}


def test_a_project_uses_the_easiest_saw_for_each_cut():
    project = Project("Test")
    thin, thick = (project.add_stock(name, make_board(thickness=size)) for name, size in (("thin", 20), ("thick", 100)))
    project.cut([BAND, SAW], thin, 200, name="leg")
    project.cut([SAW, BAND], thick, 200, name="post")
    assert [step.saw for step in project.cuts] == [SAW, BAND]
    with pytest.raises(ValueError, match="too far from the end"):
        project.cut([BAND], project.add_stock("long", make_board(length=2000)), 1000, name="rail")
    with pytest.raises(ValueError, match="at least one saw"):
        project.cut([], thin, 100, name="none")
