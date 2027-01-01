"""Full cuts in every direction. Cuts written as distances are in test_saw_cut.py.

What a saw can manage is in test_saw_advice.py, so most of these make the cut without one.
"""

import pytest
import torch

from woodtorch import Board, Cut, PlacedBoard, Project, TenonSaw, contacts
from woodtorch.board import DIMENSION, OPPOSITE
from woodtorch.cuts import split

SIZES = ("length", "far_length", "width", "thickness", "start_angle", "end_angle", "volume")
# Every direction, with a face that the saw can go in through.
WAYS = [
    ("top", "start"), ("top", "end"), ("top", "reference_edge"), ("bottom", "far_edge"),
    ("end", "bottom"), ("far_edge", "top"),
]


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(**changes):
    return Board(**{"length": 600, "width": 90, "thickness": 40, "wood": "pine", **changes})


def sizes(board):
    return {name: getattr(board, name).item() for name in SIZES}


@pytest.mark.parametrize("way, size, whole", [
    (("top", "end"), "length", 600), (("top", "reference_edge"), "width", 90), (("top", "far_edge"), "width", 90),
    (("end", "bottom"), "thickness", 40), (("reference_edge", "top"), "thickness", 40),
])
def test_the_measured_side_is_exact_and_the_kerf_comes_out_of_the_other(way, size, whole):
    board = make_board()
    piece, offcut = split(board, Cut(*way, at=15), 0.5)
    before = sizes(board)
    for part, expected in ((piece, 15), (offcut, whole - 15.5)):
        assert getattr(part, size).item() == pytest.approx(expected)
        for name in {"length", "width", "thickness"} - {size}:
            assert getattr(part, name).item() == before[name]


@pytest.mark.parametrize("angle", [60, 90, 120])
def test_a_cut_from_the_start_is_the_usual_cut(angle):
    board, saw = make_board(start_angle=70, end_angle=110), TenonSaw(kerf=0.5)
    for usual, same in zip(saw.cut(board, 300, angle), saw.cut(board, Cut("top", "start", 300, angle))):
        assert sizes(usual) == sizes(same)


@pytest.mark.parametrize("angle", [60, 90, 120])
def test_measuring_from_the_end_gives_the_same_pieces_the_other_way_round(angle):
    board, saw = make_board(start_angle=70, end_angle=110), TenonSaw(kerf=0.5)
    piece, offcut = saw.cut(board, Cut("top", "end", 200, angle))
    left, right = saw.cut(board, offcut.length, angle)
    assert piece.length.item() == 200
    assert sizes(piece) == pytest.approx(sizes(right))
    assert sizes(offcut) == pytest.approx(sizes(left))


@pytest.mark.parametrize("way", WAYS)
def test_pieces_and_sawdust_add_up_to_the_original(way):
    board = make_board(start_angle=70, end_angle=120)
    across = way[1] in ("start", "end")
    piece, offcut = split(board, Cut(*way, at=200 if across else 15), 0.5)
    # The sawdust is what a saw 15 mm in would leave between the two pieces.
    lean = (board.far_length - board.length) / board.width
    if across:
        sawdust = 0.5 * board.width * board.thickness
    elif way[1] in ("top", "bottom"):
        sawdust = board.volume * 0.5 / board.thickness
    else:
        middle = 15.25 if way[1] == "reference_edge" else 90 - 15.25
        sawdust = 0.5 * board.thickness * (board.length + middle * lean)
    torch.testing.assert_close(piece.volume + offcut.volume + sawdust, board.volume)


def test_sloping_ends_keep_their_slope_when_cut_lengthways():
    board = make_board(end_angle=45)  # 690 long at the far edge.
    near, far = split(board, Cut("top", "reference_edge", at=40), 0.5)
    assert (near.length.item(), near.far_length.item()) == pytest.approx((600, 640))
    assert (far.length.item(), far.far_length.item()) == pytest.approx((640.5, 690))
    assert far.end_angle.item() == 45


@pytest.mark.parametrize("way", WAYS)
def test_input_is_unchanged_and_history_is_recorded(way):
    board = make_board()
    before = sizes(board)
    piece, offcut = split(board, Cut(*way, at=15), 0.5)
    assert sizes(board) == before and board.made_by is None
    assert piece.made_by is offcut.made_by
    assert (piece.made_by.kind, piece.made_by.inputs, piece.made_by.faces) == ("saw_cut", (board,), (*way, OPPOSITE[way[1]]))
    assert [value.item() for value in piece.made_by.params] == [15, 90, 0.5, getattr(board, DIMENSION[way[0]]).item()]
    assert (piece.output_index, offcut.output_index) == (0, 1)


@pytest.mark.parametrize("way", WAYS)
def test_either_side_can_be_the_waste(way):
    # The line stays where it was measured, but the kerf comes out of the measured side.
    board, size = make_board(end_angle=60), DIMENSION[way[1]]
    piece, offcut = split(board, Cut(*way, at=15, waste=way[1]), 0.5)
    whole = getattr(board, size).item()
    assert getattr(piece, size).item() == pytest.approx(whole - 15) and getattr(offcut, size).item() == pytest.approx(14.5)
    same, rest = split(board, Cut(way[0], OPPOSITE[way[1]], at=whole - 15), 0.5)
    assert sizes(piece) == pytest.approx(sizes(same)) and sizes(offcut) == pytest.approx(sizes(rest))
    assert piece.made_by.faces == (*way, way[1]) and piece.made_by.params[0] == 15
    with pytest.raises(ValueError, match="waste is on one side of the line"):
        Cut(*way, at=15, waste=way[0])


def test_the_usual_cut_records_its_faces_too():
    piece, _ = TenonSaw(kerf=0.5).cut(make_board(), at=300)
    assert piece.made_by.faces == ("top", "start", "end")


@pytest.mark.parametrize("way", WAYS)
def test_gradients(way):
    def cut(length, width, thickness, start, end, at, kerf):
        board = Board(length, width, thickness, "pine", start_angle=start, end_angle=end)
        return [getattr(part, name) for part in split(board, Cut(*way, at), kerf) for name in SIZES[:4] + SIZES[-1:]]

    inputs = tuple(f64(v).requires_grad_() for v in (24.0, 8.9, 3.8, 70.0, 110.0, 12.0 if way[1] in ("start", "end") else 1.5, 0.5))
    assert torch.autograd.gradcheck(lambda *values: [v for v in cut(*values) if v.requires_grad], inputs)


@pytest.mark.parametrize("way", WAYS)
def test_batch_matches_individual_cuts(way):
    ats, kerfs = f64([[12.0], [15.0]]), f64([0.4, 0.5, 0.6])
    board = make_board(end_angle=70)
    batch = split(board, Cut(*way, ats), kerfs)
    for i in range(2):
        for j in range(3):
            for many, one in zip(batch, split(board, Cut(*way, ats[i, 0]), kerfs[j])):
                for name in SIZES:
                    torch.testing.assert_close(getattr(many, name).expand(2, 3)[i, j], getattr(one, name))


def test_grain_still_runs_along_the_length():
    piece, _ = split(make_board(), Cut("top", "reference_edge", at=40), 0.5)
    faces = PlacedBoard(piece).faces
    assert faces["far_edge"].end_grain.item() == pytest.approx(0)  # The sawn face glues well.
    assert faces["end"].end_grain.item() == pytest.approx(1)


def test_pieces_can_be_stacked_again():
    lower, upper = split(make_board(), Cut("end", "bottom", at=20), 0.5)
    assert set(contacts(PlacedBoard(upper, (0, 0, 20)), PlacedBoard(lower))) == {("bottom", "top")}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("at", [0, -1, 1000, float("nan"), f64([15.0, 1000.0])])
def test_cuts_that_miss_the_board_are_rejected(way, at):
    with pytest.raises(ValueError, match="Cut must"):
        split(make_board(), Cut(*way, at=at), 0.5)


@pytest.mark.parametrize("into, measured_from, message", [
    ("top", "bottom", "how deep the saw goes"), ("end", "end", "how deep the saw goes"),
    ("lid", "start", "Unknown face 'lid'"), ("top", "side", "Unknown face 'side'"),
])
def test_cuts_that_make_no_sense_are_rejected(into, measured_from, message):
    with pytest.raises(ValueError, match=message):
        Cut(into, measured_from, at=10)


@pytest.mark.parametrize("way", [("top", "reference_edge"), ("end", "bottom"), ("far_edge", "start")])
def test_only_cuts_across_the_top_can_be_angled(way):
    with pytest.raises(ValueError, match="can't be at an angle yet"):
        split(make_board(), Cut(*way, at=15, angle=60), 0.5)


def test_an_angle_must_be_given_to_the_cut():
    with pytest.raises(ValueError, match="Give the angle to the Cut"):
        TenonSaw(kerf=0.5).cut(make_board(), Cut("top", "start", 300), 60)


def test_projects_refuse_cuts_that_have_no_instructions_yet():
    project = Project("Test")
    board = project.add_stock("board", make_board())
    with pytest.raises(ValueError, match="no instructions"):
        project.cut(TenonSaw(kerf=0.5), board, Cut("top", "reference_edge", 40), name="strip")
    assert not project.steps
