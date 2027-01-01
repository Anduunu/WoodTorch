import pytest
import torch

from woodtorch import BandSaw, Board, Pine, Saw, TenonSaw


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(**changes):
    return Board(**{"length": 2400, "width": 89, "thickness": 38, "wood": "pine", **changes})


def test_square_cut_keeps_exact_length_and_takes_kerf_from_offcut():
    piece, offcut = TenonSaw(kerf=0.5).cut(make_board(), at=600)
    assert piece.length.item() == 600
    assert offcut.length.item() == pytest.approx(1799.5)
    assert piece.far_length.item() == pytest.approx(600)
    assert piece.length.dtype == torch.float64


def test_angled_cut_dimensions():
    piece, offcut = TenonSaw(kerf=0.5).cut(make_board(), at=600, angle=45)
    assert piece.length.item() == 600
    assert piece.far_length.item() == pytest.approx(689)
    along_edge = 0.5 * 2**0.5
    assert offcut.length.item() == pytest.approx(1800 - along_edge)
    assert offcut.far_length.item() == pytest.approx(1711 - along_edge)


@pytest.mark.parametrize("angle", [30, 60, 90, 135])
def test_pieces_and_sawdust_add_up_to_original(angle):
    board = make_board(start_angle=70, end_angle=110)
    piece, offcut = TenonSaw(kerf=0.5).cut(board, at=900, angle=angle)
    blade_path = board.width / torch.sin(torch.deg2rad(f64(float(angle))))
    sawdust = 0.5 * blade_path * board.thickness
    torch.testing.assert_close(piece.volume + offcut.volume + sawdust, board.volume)


def test_input_is_unchanged_and_history_is_recorded():
    board = make_board()
    piece, offcut = TenonSaw(kerf=0.5).cut(board, at=600, angle=60)
    assert board.length.item() == 2400
    assert board.end_angle.item() == 90
    assert board.made_by is None
    assert piece.made_by is offcut.made_by
    assert piece.made_by.kind == "saw_cut"
    assert piece.made_by.inputs == (board,)
    assert [p.item() for p in piece.made_by.params] == [600, 60, 0.5, 38]
    assert (piece.output_index, offcut.output_index) == (0, 1)
    assert piece.width is board.width


def test_gradients():
    def cut(length, width, thickness, at, angle, kerf):
        board = Board(length, width, thickness, "pine")
        piece, offcut = TenonSaw(kerf).cut(board, at, angle)
        return piece.length, piece.far_length, piece.volume, offcut.length, offcut.volume

    values = [24.0, 8.9, 3.8, 6.0, 60.0, 0.5]
    inputs = tuple(f64(v).requires_grad_() for v in values)
    assert torch.autograd.gradcheck(cut, inputs)


def test_batch_matches_individual_cuts():
    ats, kerfs, angles = f64([[600.0], [900.0]]), f64([0.4, 0.5, 0.6]), f64([45.0, 90.0, 120.0])
    batch = TenonSaw(kerfs).cut(make_board(), ats, angles)
    for i in range(2):
        for j in range(3):
            single = TenonSaw(kerfs[j]).cut(make_board(), ats[i, 0], angles[j])
            for many, one in zip(batch, single):
                for name in ("length", "far_length", "volume"):
                    many_values = getattr(many, name).expand(2, 3)
                    torch.testing.assert_close(many_values[i, j], getattr(one, name))


def test_float32_is_preserved():
    board = make_board(length=torch.tensor(2400.0, dtype=torch.float32))
    piece, offcut = TenonSaw(kerf=0.5).cut(board, at=600)
    assert {piece.length.dtype, offcut.length.dtype, offcut.volume.dtype} == {torch.float32}


@pytest.mark.parametrize(
    "at, angle",
    [(0, 90), (-1, 90), (2400, 90), (2399.8, 90), (50, 135), (2350, 45), (600, 0),
     (float("nan"), 90), (f64([600.0, 3000.0]), 90)],
)
def test_impossible_cuts_are_rejected(at, angle):
    with pytest.raises(ValueError):
        TenonSaw(kerf=0.5).cut(make_board(), at=at, angle=angle)


@pytest.mark.parametrize("changes", [{"length": 0}, {"width": -1}, {"wood": "plastic"},
                                     {"length": 50, "end_angle": 135}])
def test_invalid_boards_are_rejected(changes):
    with pytest.raises(ValueError):
        make_board(**changes)


@pytest.mark.parametrize("kerf", [0, -1, float("inf")])
def test_invalid_kerf_is_rejected(kerf):
    with pytest.raises(ValueError):
        TenonSaw(kerf)


# Band saws make the same cuts, but only in wood that fits.


def test_every_saw_makes_the_same_cut():
    assert isinstance(BandSaw(1), Saw) and isinstance(TenonSaw(1), Saw)
    board = make_board(start_angle=60)
    for by_machine, by_hand in zip(BandSaw(1).cut(board, 300, 60), TenonSaw(1).cut(board, 300, 60)):
        for name in ("length", "far_length", "volume"):
            torch.testing.assert_close(getattr(by_machine, name), getattr(by_hand, name))
        assert [p.item() for p in by_machine.made_by.params] == [300, 60, 1, 38]
    assert board.length.item() == 2400 and board.made_by is None


def test_the_fence_must_reach():
    saw = BandSaw(1)
    saw.cut(make_board(), at=300)
    saw.cut(make_board(), at=2400 - 1 - 300)  # The other side goes against the fence.
    for at in (301, 1200, 2098):
        with pytest.raises(ValueError, match="too far from the end.*300 mm from the blade. Cut nearer to an end, or use a hand saw"):
            saw.cut(make_board(), at=at)
    BandSaw(1, fence_reach=450).cut(make_board(), at=450)
    # The fence is set square to the blade, so a sloping piece can be longer than it reaches.
    sloping = make_board(start_angle=45)
    saw.cut(sloping, at=424, angle=45)
    with pytest.raises(ValueError, match="too far"):
        saw.cut(sloping, at=425, angle=45)


def test_the_fence_only_guides_cuts_parallel_to_an_end():
    saw = BandSaw(1)
    with pytest.raises(ValueError, match="isn't parallel to either end.*Trim an end to the same angle with a hand saw first"):
        saw.cut(make_board(), at=200, angle=60)
    _, trimmed = TenonSaw(0.5).cut(make_board(), at=100, angle=60)
    piece, _ = saw.cut(trimmed, at=200, angle=60)
    assert piece.length.item() == piece.far_length.item() == 200
    with pytest.raises(ValueError, match="too far"):  # The near end is close enough, but isn't parallel.
        saw.cut(make_board(end_angle=60), at=200, angle=60)


def test_wood_must_fit_under_the_guides():
    BandSaw(1).cut(make_board(thickness=150), at=100)
    with pytest.raises(ValueError, match="too thick.*Only 150 mm fits.*Use thinner wood"):
        BandSaw(1).cut(make_board(thickness=151), at=100)


def test_band_saw_gradients():
    def cut(length, width, thickness, start, at, angle, kerf):
        board = Board(length, width, thickness, "pine", start_angle=start)
        piece, offcut = BandSaw(kerf).cut(board, at, angle)
        return piece.length, piece.far_length, piece.volume, offcut.length, offcut.volume

    assert torch.autograd.gradcheck(cut, tuple(f64(v).requires_grad_() for v in (24.0, 8.9, 3.8, 60.0, 6.0, 60.0, 1.0)))


def test_band_saw_batches():
    ats, kerfs, angles = f64([[200.0], [300.0]]), f64([0.8, 1.0, 1.2]), f64([60.0, 90.0, 120.0])
    batch = BandSaw(kerfs).cut(make_board(start_angle=angles), ats, angles)
    for i in range(2):
        for j in range(3):
            single = BandSaw(kerfs[j]).cut(make_board(start_angle=angles[j]), ats[i, 0], angles[j])
            for many, one in zip(batch, single):
                for name in ("length", "far_length", "volume"):
                    torch.testing.assert_close(getattr(many, name).expand(2, 3)[i, j], getattr(one, name))
    for at, angle, words in ((f64([300.0, 1200.0]), 90, "too far"), (200, f64([90.0, 60.0]), "isn't parallel")):
        with pytest.raises(ValueError, match=words):  # Every cut in a batch must be possible.
            BandSaw(1).cut(make_board(), at, angle)


def test_wood_can_be_a_name_or_an_object():
    assert isinstance(make_board().wood, Pine)
    pine = Pine()
    assert make_board(wood=pine).wood is pine
