import pytest
import torch

from woodtorch import (
    Board, Box, Cylinder, PlacedBoard, Room, Slope, Space, clashes, overlap, rotation, stand,
)
from woodtorch.world import board_solid


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def board(position=(0, 0, 0), turn=None, length=600):
    return PlacedBoard(Board(length, 90, 20, "pine"), position, turn)


def alcove(**changes):
    return Space(**{"wall": "back", "from_corner": 500, "up": 0, "width": 700, "height": 1000, "depth": 200, **changes})


def room(*spaces, **changes):
    return Room(**{"width": 2000, "depth": 1500, "height": 2400, "wall": 300, "spaces": spaces, **changes})


def names(found):
    return {(clash.part, clash.other) for clash in found}


@pytest.mark.parametrize("position, expected", [
    ((590, 0, 0), 10), ((600, 0, 0), 0), ((605, 0, 0), -5), ((0, 0, 15), 5), ((100, 85, 0), 5),
])
def test_overlap_is_the_shortest_way_out(position, expected):
    assert overlap(board_solid(board()), board_solid(board(position))).item() == pytest.approx(expected)


def test_overlap_of_edges_that_cross_at_an_angle():
    # Neither board's faces separate these two, only the direction square to both edges.
    tilt = rotation("x", 45)
    a = board((-300, 0, 0), tilt)
    lifted = rotation("z", 90) @ tilt
    corners = PlacedBoard(a.board, (0, 0, 0), lifted).corners
    top, bottom = a.corners[..., 2].max(), corners[..., 2].min()
    for gap in (5.0, -5.0):
        b = PlacedBoard(a.board, (0, -300, top - bottom + gap), lifted)
        assert (overlap(board_solid(a), board_solid(b)) > 0).item() == (gap < 0)


def test_overlap_doesnt_depend_on_the_order():
    a, b = board_solid(board()), Cylinder(100, 300, (550, 20, -100)).solid
    torch.testing.assert_close(overlap(a, b), overlap(b, a))


@pytest.mark.parametrize("shape, volume", [
    (Box(200, 100, 300, (10, 20, 30), 25), 200 * 100 * 300),
    (Slope(200, 100, 300, (10, 20, 30), 25), 200 * 100 * 300 / 2),
    (Slope(200, 100, 300, (10, 20, 30), 25, upside_down=True), 200 * 100 * 300 / 2),
    (Cylinder(200, 300, (10, 20, 30)), torch.pi * 100**2 * 300),
])
def test_shapes_have_the_right_volume_and_face_outwards(shape, volume):
    solid = shape.solid
    total = f64(0.0)
    for face in solid.faces:
        points = solid.corners[list(face)]
        for i in range(1, len(face) - 1):
            total = total + torch.linalg.det(torch.stack((points[0], points[i], points[i + 1]))) / 6
    assert total.item() == pytest.approx(volume, rel=0.005)
    middle = solid.corners.mean(0)
    for face, normal in zip(solid.faces, solid.normals):
        assert ((solid.corners[face[0]] - middle) * normal).sum() > 0


def test_shapes_turn_about_their_own_middle():
    solid = Box(200, 100, 300, (10, 20, 0), 90).solid
    torch.testing.assert_close(solid.corners.amin(0), f64([60.0, -30.0, 0.0]))
    torch.testing.assert_close(solid.corners.amax(0), f64([160.0, 170.0, 300.0]))


def test_a_pipe_encloses_its_true_circle():
    solid = Cylinder(100, 300).solid
    flat = (solid.normals[2:, :2] * (solid.corners[:32, :2] - 50)).sum(-1)
    torch.testing.assert_close(flat, torch.full_like(flat, 50.0))


def test_wood_against_the_walls_and_floor_is_fine():
    corner = {"shelf": board((1400, 1410, 0))}
    assert not clashes(corner, room().solids)


@pytest.mark.parametrize("position, wall", [
    ((1400, 1411, 0), "back wall"), ((1401, 1410, 0), "right wall"), ((0, 0, -1), "floor"), ((0, 0, 2381), "ceiling"),
])
def test_wood_that_goes_into_the_room(position, wall):
    (clash,) = clashes({"shelf": board(position)}, room().solids)
    assert (clash.part, clash.other) == ("shelf", wall)
    assert clash.depth.item() == pytest.approx(1)


def test_an_alcove_makes_space_in_the_wall():
    # The alcove goes from x = 800 to 1500, and back to y = 1700.
    fits = {"shelf": board((850, 1610, 100))}
    assert names(clashes(fits, room().solids)) == {("shelf", "back wall")}
    assert not clashes(fits, room(alcove()).solids)
    assert clashes({"shelf": board((850, 1611, 100))}, room(alcove()).solids)
    assert clashes({"shelf": board((790, 1610, 100))}, room(alcove()).solids)
    assert clashes({"shelf": board((850, 1610, 990))}, room(alcove()).solids)


def test_spaces_can_overlap_and_go_right_through():
    window = alcove(from_corner=700, up=800, width=400, height=500, depth=300)
    both = room(alcove(), window)
    through = board((1000, 1450, 900), rotation("z", 90), length=600)
    assert not clashes({"plank": through}, both.solids)
    assert clashes({"plank": through}, room(alcove()).solids)


def test_right_wall_spaces_are_measured_from_the_corner():
    side = room(alcove(wall="right", from_corner=100))
    along, _, cut = side.cells("right")
    torch.testing.assert_close(along, f64([0.0, 700.0, 1400.0, 1500.0]))
    assert cut.max() == 200


@pytest.mark.parametrize("changes, message", [
    ({"depth": 301}, "deeper than the wall"), ({"from_corner": 1301}, "fit along the back wall"),
    ({"up": 1401}, "fit up the back wall"), ({"width": 0}, "more than zero"), ({"wall": "left"}, "Unknown wall"),
])
def test_impossible_spaces(changes, message):
    with pytest.raises(ValueError, match=message):
        room(alcove(**changes))


def test_boards_that_pass_through_each_other():
    parts = {"a": board(), "b": board((0, 0, 20)), "c": board((0, 0, 30))}
    (clash,) = clashes(parts)
    assert (clash.part, clash.other, clash.depth.item()) == ("b", "c", pytest.approx(10))


def test_standing_a_piece_in_the_room():
    parts = {"a": board((5, 6, 7)), "b": board((5, 6, 27))}
    moved = stand(parts, 1000, 1500, 0, turn=90)
    corners = torch.cat([part.corners for part in moved.values()])
    torch.testing.assert_close(corners.amin(0), f64([955.0, 900.0, 0.0]))
    torch.testing.assert_close(corners.amax(0), f64([1045.0, 1500.0, 40.0]))
    torch.testing.assert_close(parts["a"].position, f64([5.0, 6.0, 7.0]))


def test_gradients():
    def depth_into_things(size, x, turn, deep):
        spaces = [alcove(depth=deep)]
        part = board_solid(PlacedBoard(Board(size, 90, 20, "pine"), torch.stack((x, x + 700, x / 9)), rotation("z", 17)))
        wall = room(*spaces).solids["back wall"]
        shape = Slope(size, 200, 300, (x, x + 650, x / 11), turn).solid
        return overlap(part, wall).amax(-1), overlap(part, shape)

    inputs = [f64(v).requires_grad_() for v in (611.0, 903.0, 31.0, 143.0)]
    assert torch.autograd.gradcheck(depth_into_things, inputs)


def test_batches_match_one_at_a_time():
    xs, turns, deep = f64([700.0, 905.0, 1390.0]), f64([0.0, 31.0, 90.0]), f64([50.0, 143.0, 300.0])

    def measure(x, turn, deep):
        zero = torch.zeros_like(x)
        part = PlacedBoard(Board(600, 90, 20, "pine"), torch.stack((x, zero + 1450, zero + 9), -1))
        found = clashes({"a": part}, {**room(alcove(depth=deep)).solids, "pipe": Cylinder(80, 900, (x, 1400, 0), turn).solid})
        moved = stand({"a": part}, x, 1500, 0, turn)["a"].corners
        return {clash.other: clash.depth for clash in found}, moved

    together, moved = measure(xs, turns, deep)
    assert set(together) == {"back wall", "pipe"}
    for i in range(3):
        alone, alone_moved = measure(xs[i], turns[i], deep[i])
        torch.testing.assert_close(moved[i], alone_moved)
        for name, depth in together.items():
            if depth[i] > 0.05:
                torch.testing.assert_close(depth[i], alone[name])


def test_inputs_are_unchanged():
    position, width = f64([1.0, 2.0, 3.0]), f64(200.0)
    before = position.clone(), width.clone()
    solid = Box(width, 100, 300, position.unbind(), 40).solid
    overlap(solid, solid)
    assert torch.equal(position, before[0]) and torch.equal(width, before[1])
