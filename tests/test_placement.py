import pytest
import torch

from woodtorch import Board, PlacedBoard, TenonSaw, contacts, rotation
from woodtorch.placement import Frame


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(length=600, **changes):
    return Board(**{"length": length, "width": 90, "thickness": 20, "wood": "pine", **changes})


def test_corners_of_an_angled_board():
    corners = PlacedBoard(make_board(end_angle=45), position=(1, 2, 3)).corners
    bottom = [[0, 0, 0], [600, 0, 0], [690, 90, 0], [0, 90, 0]]
    top = [[x, y, 20] for x, y, _ in bottom]
    torch.testing.assert_close(corners, f64(bottom + top) + f64([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("axis, start, expected", [
    ("x", [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ("y", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ("z", [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
])
def test_rotation_follows_right_hand_rule(axis, start, expected):
    torch.testing.assert_close(rotation(axis, 90) @ f64(start), f64(expected))


def test_face_normals_point_outwards():
    turn = rotation("z", 30) @ rotation("x", 50)
    placed = PlacedBoard(make_board(start_angle=70, end_angle=45), (5, 6, 7), turn)
    centre = placed.corners.mean(-2)
    for face in placed.faces.values():
        assert ((face.corners.mean(-2) - centre) * face.normal).sum() > 0


def test_stacked_boards_touch_top_to_bottom():
    lower = PlacedBoard(make_board())
    upper = PlacedBoard(make_board(), position=(100, 0, 20))
    assert set(contacts(lower, upper)) == {("top", "bottom")}


def test_shelf_end_touches_upright():
    shelf = PlacedBoard(make_board())
    upright = PlacedBoard(make_board(900), (600, 0, 300), rotation("y", 90))
    assert set(contacts(shelf, upright)) == {("end", "bottom")}


def test_mitred_ends_touch_after_turning_a_corner():
    first = PlacedBoard(make_board(end_angle=45))
    turn = rotation("z", -90)
    second_board = make_board(start_angle=135)
    second = PlacedBoard(second_board, (600, 0, 0), turn)
    assert ("end", "start") in contacts(first, second)


@pytest.mark.parametrize("position", [
    (0, 0, 21),  # gap
    (600, 0, 20),  # edges only
    (0, 0, 19),  # passing through
    (700, 0, 20),  # same plane, apart
])
def test_boards_that_do_not_press_together(position):
    assert not contacts(PlacedBoard(make_board()), PlacedBoard(make_board(), position))


def test_batched_heights():
    heights = f64([20.0, 25.0, 20.0])
    upper = PlacedBoard(make_board(), (0, 0, heights))
    found = contacts(PlacedBoard(make_board()), upper)
    assert found["top", "bottom"].tolist() == [True, False, True]


def test_batched_corners_match_individual_ones():
    lengths, angles = f64([[500.0], [600.0]]), f64([10.0, 20.0, 30.0])
    batch = PlacedBoard(make_board(lengths), (1, 2, angles), rotation("y", angles)).corners
    assert batch.shape == (2, 3, 8, 3)
    for i in range(2):
        for j in range(3):
            single = PlacedBoard(
                make_board(lengths[i, 0]), (1, 2, angles[j]), rotation("y", angles[j])
            )
            torch.testing.assert_close(batch[i, j], single.corners)


def test_gradients():
    def corners(length, width, end_angle, x, turn):
        board = Board(length, width, 2.0, "pine", end_angle=end_angle)
        return PlacedBoard(board, (x, 0.0, 0.0), rotation("y", turn)).corners

    values = [24.0, 8.9, 60.0, 3.0, 25.0]
    assert torch.autograd.gradcheck(corners, tuple(f64(v).requires_grad_() for v in values))


def test_placing_leaves_board_and_history_unchanged():
    piece, _ = TenonSaw(0.5).cut(make_board(), at=300)
    placed = PlacedBoard(piece, (1, 2, 3), rotation("x", 90))
    assert placed.board is piece
    assert piece.length.item() == 300
    assert piece.made_by.kind == "saw_cut"


@pytest.mark.parametrize("arguments", [
    {"position": (0, 0)},
    {"position": (0, 0, float("nan"))},
    {"rotation": 2 * torch.eye(3)},
    {"rotation": torch.diag(torch.tensor([1.0, 1.0, -1.0]))},
])
def test_invalid_placements_are_rejected(arguments):
    with pytest.raises(ValueError):
        PlacedBoard(make_board(), **arguments)


def test_moving_a_board():
    part = PlacedBoard(make_board(), (1, 2, 3), rotation("y", 30))
    before = part.corners.clone()
    moved = part.moved((10, 0, -5))
    torch.testing.assert_close(moved.corners, before + f64([10.0, 0.0, -5.0]))
    torch.testing.assert_close(part.corners, before)
    assert moved.board is part.board

    steps = f64([[10.0, 0.0, 0.0], [0.0, 20.0, 5.0]])
    batch = part.moved(steps).corners
    for i in range(2):
        torch.testing.assert_close(batch[i], part.moved(steps[i]).corners)

    def corners(x, step):
        return PlacedBoard(make_board(), (x, 0.0, 0.0)).moved((step, 0.0, step)).corners

    assert torch.autograd.gradcheck(corners, tuple(f64(v).requires_grad_() for v in (1.0, 9.0)))


def test_corners_and_faces_are_worked_out_once():
    part = PlacedBoard(Board(300, 90, 20, "pine"), (1, 2, 3))
    assert part.corners is part.corners
    assert part.faces["top"].normal is part.faces["top"].normal
    part.faces.clear()  # This is only a copy.
    assert len(part.faces) == 6


def test_remembering_never_loses_gradients():
    length = torch.tensor(300.0, dtype=torch.float64, requires_grad=True)
    part = PlacedBoard(Board(length, 90, 20, "pine"))
    with torch.no_grad():
        part.corners, part.faces["end"].normal
    for _ in range(2):  # Each has a graph of its own, so going backwards twice is fine.
        length.grad = None
        (part.corners[1, 0] + part.faces["end"].corners[0, 0]).backward()
        assert length.grad == 2
    # Asking for gradients later works too.
    width = torch.tensor(90.0, dtype=torch.float64)
    part = PlacedBoard(Board(300, width, 20, "pine"))
    assert not part.corners.requires_grad
    width.requires_grad_()
    assert part.corners.requires_grad and part.faces["far_edge"].corners.requires_grad


def test_remembering_in_inference_mode():
    part = PlacedBoard(Board(300, 90, 20, "pine"))
    with torch.inference_mode():
        part.corners
    move = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    ((part.corners + move) ** 2).sum().backward()
    assert move.grad is not None


def back_wall():
    """A wall that runs from right to left, seen from outside: along it, into it, then up."""
    return Frame.of((1000, 600, 50), (-1, 0, 0), (0, -1, 0), (0, 0, 1))


def test_a_frame_places_a_board_by_its_lowest_corner():
    board, wall = make_board(300), back_wall()
    for along, across in ((1, 3), (3, 1), (-1, 3), (1, -2), (2, 1)):
        measured = (wall.put(board, (40, 5, 10), along, across).corners - wall.origin) @ wall.axes
        size = {abs(along) - 1: 300.0, abs(across) - 1: 90.0}
        torch.testing.assert_close(measured.amin(0), f64([40.0, 5.0, 10.0]))
        torch.testing.assert_close(measured.amax(0), f64([low + size.get(axis, 20.0) for axis, low in enumerate((40.0, 5.0, 10.0))]))
    assert (wall.point(40, 5, 10).tolist(), wall.way(1, 0, 2).tolist()) == ([960, 595, 60], [-1, 0, 2])
    assert board.length == 300


def test_a_frame_has_gradients_and_takes_batches():
    def corners(length, x, y, z, right):
        return Frame.of((right, 600, 50), (-1, 0, 0), (0, -1, 0), (0, 0, 1)).put(make_board(length), (x, y, z), 1, 3).corners

    values = (300.0, 40.0, 5.0, 10.0, 1000.0)
    assert torch.autograd.gradcheck(corners, tuple(f64(value).requires_grad_() for value in values))
    lengths, lows = f64([200.0, 300.0]), f64([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    both = back_wall().put(make_board(lengths), lows, 1, 3).corners
    for i in range(2):
        torch.testing.assert_close(both[i], back_wall().put(make_board(lengths[i]), lows[i], 1, 3).corners)
