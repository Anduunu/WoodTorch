import pytest
import torch

from woodtorch import Board, Glue, PlacedBoard, Screw, Suitability, rotation
from woodtorch.connections._depth import _depth
from woodtorch.connections._edge_distance import _edge_distance


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(length=600, **changes):
    return Board(**{"length": length, "width": 90, "thickness": 20, "wood": "pine", **changes})


def stacked(gap=0.0, lower_thickness=40):
    """An upper board lying on a thicker lower one; they meet at z = 0."""
    upper = PlacedBoard(make_board(), (0, 0, gap))
    lower = PlacedBoard(make_board(thickness=lower_thickness), (0, 0, -lower_thickness))
    return upper, "bottom", lower, "top"


def upright_and_shelf():
    """A shelf whose end meets the inside of an upright at x = 0."""
    upright = PlacedBoard(make_board(900), (-20, 0, 300), rotation("y", 90))
    return upright, "top", PlacedBoard(make_board()), "start"


def test_glue_suits_long_grain():
    joint = Glue().join(*stacked())
    assert joint.advice.worst is Suitability.GOOD
    assert joint.advice.fix == ""
    assert (joint.kind, joint.faces, joint.params) == ("glue", ("bottom", "top"), ())


@pytest.mark.parametrize("angle", [90, 45])
def test_glue_is_weak_on_end_grain_and_mitres(angle):
    first = PlacedBoard(make_board(end_angle=angle))
    second = PlacedBoard(make_board(start_angle=angle), (600, 0, 0))
    advice = Glue().join(first, "end", second, "start").advice
    assert advice.worst is Suitability.WEAK
    assert "end grain" in advice.reason
    assert "screws" in advice.fix


def test_glue_cannot_fill_a_gap():
    assert Glue().join(*stacked(gap=1.0)).advice.worst is Suitability.UNSUITABLE


def test_good_screw_and_its_record():
    parts = stacked()
    joint = Screw(length=50, diameter=4).join(*parts, at=(300, 45, 0))
    assert joint.advice.worst is Suitability.GOOD
    assert joint.parts == (parts[0], parts[2])
    assert [p.item() for p in joint.params] == [300, 45, 0, 50, 4]


@pytest.mark.parametrize("length, at, rating, words", [
    (20, (300, 45, 0), Suitability.UNSUITABLE, "too short"),
    (60, (300, 45, 0), Suitability.UNSUITABLE, "come out"),
    (50, (700, 45, 0), Suitability.UNSUITABLE, "misses"),
    (50, (300, 45, 5), Suitability.UNSUITABLE, "misses"),
    (50, (300, 5, 0), Suitability.WEAK, "split"),
    (30, (300, 45, 0), Suitability.WEAK, "Less than half"),
])
def test_screw_problems_are_explained(length, at, rating, words):
    advice = Screw(length, 4).join(*stacked(), at=at).advice
    assert advice.worst is rating
    assert words in advice.reason
    assert advice.fix


def test_screw_into_shelf_end_is_weak():
    advice = Screw(50, 4).join(*upright_and_shelf(), at=(0, 45, 10)).advice
    assert advice.worst is Suitability.WEAK
    assert "end grain" in advice.reason


def test_worst_problem_wins():
    advice = Screw(20, 4).join(*stacked(), at=(300, 5, 0)).advice
    assert advice.worst is Suitability.UNSUITABLE
    assert "too short" in advice.reason


def test_batched_screws_match_individual_ones():
    lengths, ys = f64([[20.0], [30.0], [50.0], [60.0]]), f64([5.0, 45.0])
    batch = Screw(lengths, 4).join(*stacked(), at=(300, ys, 0)).advice
    assert batch.rating.shape == (4, 2)
    for i in range(4):
        for j in range(2):
            single = Screw(lengths[i, 0], 4).join(*stacked(), at=(300, ys[j], 0)).advice
            assert batch.rating[i, j] == single.rating


def test_batched_glue_gaps():
    advice = Glue().join(*stacked(gap=f64([0.0, 1.0]))).advice
    assert advice.rating.tolist() == [Suitability.GOOD, Suitability.UNSUITABLE]


def test_depth_in_an_angled_board_is_exact():
    part = PlacedBoard(make_board(end_angle=45))
    depth = _depth(part, f64([0.0, 30.0, 10.0]), f64([1.0, 0.0, 0.0]))
    assert depth.item() == pytest.approx(630)


def test_gradients():
    def measure(length, thickness, turn, x, y):
        board = Board(length, 9.0, thickness, "pine", end_angle=60)
        part = PlacedBoard(board, rotation=rotation("z", turn))
        point = torch.stack((x, y, torch.zeros_like(x)))
        face = part.faces["bottom"]
        return _depth(part, point, -face.normal), _edge_distance(face, point)

    values = [24.0, 2.0, 5.0, 8.0, 4.0]
    assert torch.autograd.gradcheck(measure, tuple(f64(v).requires_grad_() for v in values))


def test_inputs_are_unchanged():
    upper, upper_face, lower, lower_face = stacked()
    before = upper.corners.clone(), lower.corners.clone()
    Screw(50, 4).join(upper, upper_face, lower, lower_face, at=(300, 45, 0))
    assert torch.equal(upper.corners, before[0])
    assert torch.equal(lower.corners, before[1])


def test_invalid_input_is_rejected():
    upper, _, lower, _ = stacked()
    with pytest.raises(ValueError, match="Unknown face"):
        Glue().join(upper, "underside", lower, "top")
    with pytest.raises(ValueError, match="three coordinates"):
        Screw(50, 4).join(*stacked(), at=(300, 45))
    with pytest.raises(ValueError, match="finite"):
        Screw(50, 4).join(*stacked(), at=(300, 45, float("nan")))
    for length, diameter in ((0, 4), (50, -1)):
        with pytest.raises(ValueError):
            Screw(length, diameter)
