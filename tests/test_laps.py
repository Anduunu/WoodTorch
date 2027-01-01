import pytest
import torch

from woodtorch import (
    Board, BandSaw, Cut, Glue, Lap, PlacedBoard, Project, Screw, Suitability, TenonSaw, clashes, combine_glue,
    combine_glue_and_screws, contacts, cut_lap, rotation, stand,
)
from woodtorch.connections._depth import _depth
from woodtorch.guides import board_item
from woodtorch.placement._faces import _FACE_CORNERS

SIDES = ("top", "bottom", "reference_edge", "far_edge")


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(**changes):
    return Board(**{"length": 300, "width": 60, "thickness": 40, "wood": "pine", **changes})


def volume_inside(corners):
    """The volume inside some four-sided faces, which is only right if they close up and all face outwards."""
    a, b, c, d = corners.unbind(-2)
    return sum((p * torch.linalg.cross(q, r)).sum(-1) for p, q, r in ((a, b, c), (a, c, d))).sum(-1) / 6


def half_lap(depth=20.0, **move):
    """Two L-shaped boards that make a corner. They meet where z = 20, over x and y from 0 to 40."""
    square = Board(300, 40, 40, "pine")
    rail = PlacedBoard(cut_lap(square, Lap("start", "top", length=40, depth=20)))
    leg = PlacedBoard(
        cut_lap(square, Lap("start", "bottom", length=40, depth=depth)), move.get("position", (40, 0, 0)), rotation("z", 90),
    )
    return leg, rail


@pytest.mark.parametrize("end", ["start", "end"])
@pytest.mark.parametrize("into", SIDES)
def test_a_lap_leaves_the_right_shape(end, into):
    board = make_board()
    part = cut_lap(board, Lap(end, into, length=50, depth=15))
    across = 60 if into in ("top", "bottom") else 40
    assert part.volume.item() == pytest.approx(300 * 60 * 40 - 50 * 15 * across)
    assert [part.length.item(), part.width.item(), part.thickness.item()] == [300, 60, 40]
    # Nothing happens to the board that it was cut from.
    assert board.laps == () and board.volume.item() == 300 * 60 * 40
    assert part.made_by.kind == "lap" and part.made_by.inputs == (board,) and part.made_by.faces == (end, into)
    assert [size.item() for size in part.made_by.params] == [50, 15]

    placed = PlacedBoard(part, (10, 20, 30), rotation("x", 30) @ rotation("z", 70))
    torch.testing.assert_close(volume_inside(placed.every_face.corners), part.volume)
    each = volume_inside(PlacedBoard(part).solids[:, _FACE_CORNERS, :])
    assert len(each) == 2 and each.sum().item() == pytest.approx(part.volume.item())
    faces = PlacedBoard(part).faces
    plain = PlacedBoard(board).faces
    torch.testing.assert_close(faces[f"cheek_at_{end}"].normal, plain[into].normal)
    torch.testing.assert_close(faces[f"shoulder_at_{end}"].normal, plain[end].normal)
    assert faces[f"cheek_at_{end}"].end_grain == 0 and faces[f"shoulder_at_{end}"].end_grain == 1
    assert list(faces)[:6] == list(plain) and len(faces) == 10


def test_the_face_names_of_one_lap():
    assert set(PlacedBoard(cut_lap(make_board(), Lap("end", "top", 50, 20))).faces) == {
        "bottom", "top", "reference_edge", "far_edge", "start", "end",
        "cheek_at_end", "shoulder_at_end", "reference_edge_at_end", "far_edge_at_end",
    }


@pytest.mark.parametrize("first, second", [("top", "top"), ("top", "bottom"), ("top", "far_edge"), ("reference_edge", "far_edge")])
def test_a_lap_at_each_end(first, second):
    part = cut_lap(cut_lap(make_board(), Lap("start", first, 50, 20)), Lap("end", second, 70, 10))
    assert [lap.end for lap in part.laps] == ["start", "end"]
    torch.testing.assert_close(volume_inside(PlacedBoard(part).every_face.corners), part.volume)
    assert part.made_by.inputs[0].made_by.kind == "lap"


@pytest.mark.parametrize("into", SIDES)
def test_the_other_end_may_slope(into):
    for angle in (45, 120):
        part = cut_lap(make_board(start_angle=angle), Lap("end", into, 50, 20))
        torch.testing.assert_close(volume_inside(PlacedBoard(part).every_face.corners), part.volume)


@pytest.mark.parametrize("lap, changes, words", [
    (Lap("end", "top", 50, 40), {}, "less than the board's thickness"),
    (Lap("end", "far_edge", 50, 60), {}, "less than the board's width"),
    (Lap("end", "top", 50, 0), {}, "more than 0"),
    (Lap("end", "top", 0, 20), {}, "length must be positive"),
    (Lap("end", "top", 300, 20), {}, "isn't enough board"),
    (Lap("end", "top", 250, 20), {"start_angle": 45}, "isn't enough board"),
    (Lap("end", "top", 50, 20), {"end_angle": 45}, "square end"),
])
def test_laps_that_do_not_fit(lap, changes, words):
    with pytest.raises(ValueError, match=words):
        cut_lap(make_board(**changes), lap)


def test_laps_are_checked_and_explained():
    with pytest.raises(ValueError, match="Unknown end 'top'"):
        Lap("top", "end", 50, 20)
    with pytest.raises(ValueError, match="can't go into 'end'"):
        Lap("end", "end", 50, 20)
    part = cut_lap(make_board(), Lap("end", "top", 50, 20))
    with pytest.raises(ValueError, match="already a lap at this end"):
        cut_lap(part, Lap("end", "bottom", 20, 5))
    with pytest.raises(ValueError, match="isn't enough board"):
        cut_lap(part, Lap("start", "bottom", 250, 5))
    assert "laps=(Lap('end', 'top', length=50, depth=20),)" in repr(part)
    for saw in (TenonSaw(1), BandSaw(1)):
        with pytest.raises(ValueError, match="Cut it to size first"):
            saw.cut(part, Cut("top", "start", 100))


def test_lap_gradients():
    def shape(length, width, thickness, start, along, depth):
        part = cut_lap(Board(length, width, thickness, "pine", start_angle=start), Lap("end", "top", along, depth))
        placed = PlacedBoard(part)
        return part.volume, placed.every_face.corners, placed.solids

    assert torch.autograd.gradcheck(shape, tuple(f64(v).requires_grad_() for v in (30.0, 6.0, 4.0, 70.0, 5.0, 2.0)))


@pytest.mark.parametrize("into", SIDES)
def test_lap_batches(into):
    lengths, depths, widths = f64([[40.0], [50.0]]), f64([10.0, 15.0, 20.0]), f64([60.0, 70.0, 80.0])
    many = cut_lap(make_board(width=widths), Lap("end", into, lengths, depths))
    placed = PlacedBoard(many, (1, 2, 3), rotation("z", 30))
    for i in range(2):
        for j in range(3):
            one = cut_lap(make_board(width=widths[j]), Lap("end", into, lengths[i, 0], depths[j]))
            alone = PlacedBoard(one, (1, 2, 3), rotation("z", 30))
            torch.testing.assert_close(many.volume[i, j], one.volume)
            torch.testing.assert_close(placed.every_face.corners[i, j], alone.every_face.corners)
            torch.testing.assert_close(placed.solids[i, j], alone.solids)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("into", SIDES)
def test_a_mirrored_lap_is_a_mirror_image(axis, into):
    part = PlacedBoard(cut_lap(make_board(), Lap("end", into, 50, 15)), (10, 20, 30), rotation("x", 30) @ rotation("z", 70))
    mirrored = part.mirrored(axis, at=5)
    expected = part.every_face.corners.flatten(0, 1).clone()
    expected[:, "xyz".index(axis)] = 10 - expected[:, "xyz".index(axis)]
    found = mirrored.every_face.corners.flatten(0, 1)
    apart = (expected[:, None] - found).norm(dim=-1)
    assert apart.amin(0).max() < 1e-9 and apart.amin(1).max() < 1e-9
    swapped = {"top": "bottom", "bottom": "top"}.get(into, into)
    assert mirrored.board.laps[0].into == swapped and mirrored.board.made_by.faces == ("end", swapped)
    assert mirrored.board.made_by.inputs == part.board.made_by.inputs


# Two of them together


def test_a_half_lap_touches_on_three_pairs_of_faces():
    assert set(contacts(*half_lap())) == {
        ("cheek_at_start", "cheek_at_start"),
        ("reference_edge_at_start", "shoulder_at_start"),
        ("shoulder_at_start", "far_edge_at_start"),
    }


def test_a_half_lap_fits_with_no_clash():
    leg, rail = half_lap()
    assert clashes({"leg": leg, "rail": rail}) == []
    # Without the laps, they fill the same space.
    whole = {name: PlacedBoard(Board(300, 40, 40, "pine"), part.position, part.rotation) for name, part in (("leg", leg), ("rail", rail))}
    assert clashes(whole)[0].depth.item() == pytest.approx(40)
    # A lap that isn't deep enough doesn't close up.
    (clash,) = clashes(dict(zip(("leg", "rail"), half_lap(depth=17.0))))
    assert (clash.part, clash.other, round(clash.depth.item(), 6)) == ("leg", "rail", 3)
    pair = {"leg": leg, "other": PlacedBoard(make_board(), (0, 500, 0)), "rail": rail, "low": PlacedBoard(make_board(), (100, 0, 30))}
    assert [(one.part, one.other) for one in clashes(pair)] == [("rail", "low")]


def test_laps_stand_on_the_floor():
    leg, rail = half_lap()
    moved = stand({"leg": leg, "rail": rail}, middle=0, back=0, bottom=100)
    assert set(contacts(moved["leg"], moved["rail"])) == set(contacts(leg, rail))
    assert min(part.solids[..., 2].min().item() for part in moved.values()) == pytest.approx(100)


def test_every_face_of_a_half_lap_is_glued():
    joints = Glue().join_all(*half_lap())
    assert [joint.advice.worst for joint in joints] == [Suitability.GOOD, Suitability.WEAK, Suitability.WEAK]
    assert joints[0].faces == ("cheek_at_start", "cheek_at_start") and {joint.kind for joint in joints} == {"glue"}
    together = combine_glue([joint.advice for joint in joints])
    assert together.worst is Suitability.GOOD and "long-grain faces hold this joint" in together.reason


def test_glue_on_one_pair_of_faces_is_as_before():
    upper, lower = PlacedBoard(make_board(), (0, 0, 40)), PlacedBoard(make_board())
    (joint,) = Glue().join_all(upper, lower)
    assert joint.faces == ("bottom", "top")
    assert combine_glue([joint.advice]) is joint.advice
    with pytest.raises(ValueError, match="don't touch"):
        Glue().join_all(upper.moved((0, 0, 1)), lower)
    with pytest.raises(ValueError, match="at least one"):
        combine_glue([])


def test_end_grain_alone_is_still_weak():
    # The ends of the laps are left 5 mm short of each other, so only the shoulder touches.
    leg, rail = half_lap(position=(40, 0, 5))
    joints = Glue().join_all(leg, rail)
    assert {joint.faces[1] for joint in joints} == {"shoulder_at_start", "far_edge_at_start"}
    together = combine_glue([joint.advice for joint in joints])
    assert together.worst is Suitability.WEAK and "end grain" in together.reason and "screws" in together.fix


def test_glue_batches():
    # The second design has a gap between the cheeks.
    advice = combine_glue([joint.advice for joint in Glue().join_all(*half_lap(position=(40, 0, f64([0.0, 5.0]))))])
    assert advice.rating.tolist() == [Suitability.GOOD, Suitability.WEAK]


def screw(length, at=(20, 20, 20)):
    leg, rail = half_lap()
    return Screw(length, 4).join(leg, "cheek_at_start", rail, "cheek_at_start", at=at).advice


def test_screws_know_how_thin_a_lap_is():
    # Each lap is 20 thick, though the boards are 40.
    assert screw(15).worst is Suitability.UNSUITABLE and "too short" in screw(15).reason
    assert screw(40).worst is Suitability.UNSUITABLE and "come out of the second board" in screw(40).reason
    assert screw(35).worst is Suitability.WEAK and "add glue" in screw(35).fix
    assert "misses" in screw(35, at=(60, 20, 20)).reason
    assert "close to an edge" in screw(35, at=(37, 20, 20)).reason
    glue = combine_glue([joint.advice for joint in Glue().join_all(*half_lap())])
    both = combine_glue_and_screws(glue, [screw(35)])
    assert both.worst is Suitability.GOOD and "glue holds this joint" in both.reason


@pytest.mark.parametrize("point, direction, expected", [
    ((270.0, 30, 20), (0, 0, -1), 20),  # Through the lap.
    ((100.0, 30, 40), (0, 0, -1), 40),  # Through the whole board.
    ((300.0, 30, 10), (-1, 0, 0), 300),  # From the end, along the lap and into the rest.
    ((250.0, 30, 30), (-1, 0, 0), 250),  # From the shoulder.
    ((270.0, 30, 30), (0, 0, -1), 0),  # In the gap.
])
def test_depth_past_laps(point, direction, expected):
    part = PlacedBoard(cut_lap(make_board(), Lap("end", "top", 50, 20)))
    assert _depth(part, f64(point), f64([float(d) for d in direction])).item() == pytest.approx(expected)


def test_depth_past_laps_has_gradients_and_batches():
    turn = rotation("z", 90)

    def depth(x, lap_length, lap_depth):
        part = PlacedBoard(cut_lap(make_board(), Lap("end", "top", lap_length, lap_depth)), rotation=turn)
        return _depth(part, torch.stack((f64(-30.0), x, f64(10.0))), f64([0.0, -1.0, 0.0])), _depth(part, torch.stack((f64(-30.0), x, f64(0.0))), f64([0.0, 0.0, 1.0]))

    assert torch.autograd.gradcheck(depth, tuple(f64(v).requires_grad_() for v in (280.0, 50.0, 20.0)))
    many = PlacedBoard(cut_lap(make_board(), Lap("end", "top", 50, f64([10.0, 20.0]))))
    assert _depth(many, f64([270.0, 30, 0]), f64([0.0, 0, 1])).tolist() == [30, 20]


def test_projects_refuse_laps_until_they_can_be_explained():
    part, project = cut_lap(make_board(), Lap("end", "top", 50, 20)), Project("Test")
    with pytest.raises(ValueError, match="no instructions for cutting one.*Lay one board on the other"):
        project.add_stock("board", part)
    with pytest.raises(ValueError, match="no instructions"):
        project.place("leg", part, (0, 0, 0))


def test_an_l_shaped_board_is_drawn_without_its_lap():
    part = PlacedBoard(cut_lap(make_board(), Lap("end", "top", 50, 20)), (5, 5, 5))
    mesh = board_item(part).mesh
    assert volume_inside(torch.cat((mesh.triangles, mesh.triangles[:, 2:]), 1)).item() == pytest.approx(part.board.volume.item())
    plain = PlacedBoard(make_board())
    assert len(board_item(plain).mesh.triangles) == 12
