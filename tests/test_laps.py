from dataclasses import replace

import pytest
import torch

from woodtorch import (
    BandSaw, Board, Cut, FoldingWorkbench, Glue, PlacedBoard, Practicality, Project, Screw, Suitability, Table, TenonSaw, Toolbox,
    clashes, combine_glue, combine_glue_and_screws, contacts, rank_saws, rotation, stand,
)
from woodtorch.board import DIMENSION, OPPOSITE
from woodtorch.connections._depth import _depth
from woodtorch.guides import board_item, stood_up
from woodtorch.holding import first_hold
from woodtorch.placement._faces import _FACE_CORNERS

SIDES = ("top", "bottom", "reference_edge", "far_edge")
SAW, BAND = TenonSaw(0.5), BandSaw(1)


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def make_board(**changes):
    return Board(**{"length": 300, "width": 60, "thickness": 40, "wood": "pine", **changes})


def saw_lap(board, lap, saw=SAW):
    """Saw a lap the way that people do: the shoulder, then the cheek. Gives the board and the waste."""
    end, into, length, depth = lap
    slotted, nothing = saw.cut(board, Cut(into, end, length, depth=depth, waste=end))
    assert nothing is None
    return saw.cut(slotted, Cut(end, OPPOSITE[into], getattr(board, DIMENSION[into]) - depth, depth=length))


def l_shaped(board, lap):
    return saw_lap(board, lap)[0]


def volume_inside(corners):
    """The volume inside some four-sided faces, which is only right if they close up and all face outwards."""
    a, b, c, d = corners.unbind(-2)
    return sum((p * torch.linalg.cross(q, r)).sum(-1) for p, q, r in ((a, b, c), (a, c, d))).sum(-1) / 6


def half_lap(depth=20.0, **move):
    """Two L-shaped boards that make a corner. They meet where z = 20, over x and y from 0 to 40."""
    square = Board(300, 40, 40, "pine")
    rail = PlacedBoard(l_shaped(square, ("start", "top", 40, 20)))
    leg = PlacedBoard(
        l_shaped(square, ("start", "bottom", 40, depth)), move.get("position", (40, 0, 0)), rotation("z", 90),
    )
    return leg, rail


@pytest.mark.parametrize("end", ["start", "end"])
@pytest.mark.parametrize("into", SIDES)
def test_a_lap_leaves_the_right_shape(end, into):
    board = make_board()
    part = l_shaped(board, (end, into, 50, 15))
    across = 60 if into in ("top", "bottom") else 40
    assert part.volume.item() == pytest.approx(300 * 60 * 40 - 50 * 15 * across)
    assert [part.length.item(), part.width.item(), part.thickness.item()] == [300, 60, 40]
    # Nothing happens to the board that it was cut from.
    assert board.laps == () and board.volume.item() == 300 * 60 * 40
    (lap,) = part.laps
    assert (lap.end, lap.into, lap.length.item(), lap.depth.item()) == (end, into, 50, 15) and part.slots == ()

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
    assert set(PlacedBoard(l_shaped(make_board(), ("end", "top", 50, 20))).faces) == {
        "bottom", "top", "reference_edge", "far_edge", "start", "end",
        "cheek_at_end", "shoulder_at_end", "reference_edge_at_end", "far_edge_at_end",
    }


@pytest.mark.parametrize("first, second", [("top", "top"), ("top", "bottom"), ("top", "far_edge"), ("reference_edge", "far_edge")])
def test_a_lap_at_each_end(first, second):
    part = l_shaped(l_shaped(make_board(), ("start", first, 50, 20)), ("end", second, 70, 10))
    assert [lap.end for lap in part.laps] == ["start", "end"]
    torch.testing.assert_close(volume_inside(PlacedBoard(part).every_face.corners), part.volume)
    assert part.made_by.inputs[0].made_by.kind == "saw_cut"


@pytest.mark.parametrize("into", SIDES)
def test_the_other_end_may_slope(into):
    for angle in (45, 120):
        part = l_shaped(make_board(start_angle=angle), ("end", into, 50, 20))
        torch.testing.assert_close(volume_inside(PlacedBoard(part).every_face.corners), part.volume)


# Cuts that stop part way


@pytest.mark.parametrize("saw", [SAW, BAND])
@pytest.mark.parametrize("end", ["start", "end"])
@pytest.mark.parametrize("into", SIDES)
def test_two_cuts_account_for_all_the_wood(saw, end, into):
    board, kerf = make_board(), saw.kerf.item()
    across = 60 if into in ("top", "bottom") else 40
    slotted, _ = saw.cut(board, Cut(into, end, 50, depth=15, waste=end))
    assert slotted.volume.item() == pytest.approx(board.volume.item() - kerf * 15 * across)
    assert len(slotted.slots) == 1 and slotted.laps == () and board.slots == ()
    part, waste = saw_lap(board, (end, into, 50, 15), saw)
    # The sawdust is two slots that share a corner.
    dust = (50 * 15 - (50 - kerf) * (15 - kerf)) * across
    assert (part.volume + waste.volume).item() == pytest.approx(board.volume.item() - dust)
    assert waste.length.item() == 50 - kerf and getattr(waste, DIMENSION[into]).item() == pytest.approx(15 - kerf)
    assert waste.laps == waste.slots == ()


def test_part_way_cuts_are_recorded():
    board = make_board()
    slotted, _ = SAW.cut(board, Cut("top", "start", 50, depth=20, waste="start"))
    part, waste = SAW.cut(slotted, Cut("start", "bottom", 20, depth=50))
    assert slotted.made_by.kind == part.made_by.kind == "saw_cut"
    assert slotted.made_by.inputs == (board,) and slotted.made_by.faces == ("top", "start", "start")
    assert [value.item() for value in slotted.made_by.params] == [50, 90, 0.5, 20]
    assert part.made_by is waste.made_by and part.made_by.inputs == (slotted,) and part.made_by.faces == ("start", "bottom", "top")
    assert (part.output_index, waste.output_index) == (0, 1)


def test_the_cheek_can_be_cut_first():
    cheek, nothing = SAW.cut(make_board(), Cut("end", "bottom", 20, depth=50))
    part, waste = SAW.cut(cheek, Cut("top", "end", 50, depth=20, waste="end"))
    same, _ = saw_lap(make_board(), ("end", "top", 50, 20))
    assert nothing is None and waste is not None
    torch.testing.assert_close(PlacedBoard(part).every_face.corners, PlacedBoard(same).every_face.corners)


def test_measuring_from_either_side_is_the_same():
    near, _ = SAW.cut(make_board(), Cut("top", "end", 50, depth=20, waste="end"))
    far, _ = SAW.cut(make_board(), Cut("top", "start", 250, depth=20))
    for one in (near, far):
        part, _ = SAW.cut(one, Cut("end", "top", 20, depth=50, waste="top"))
        assert [part.laps[0].length.item(), part.laps[0].depth.item()] == [50, 20]


def test_cuts_that_stop_short_leave_two_slots():
    slotted, _ = SAW.cut(make_board(), Cut("top", "start", 50, depth=20, waste="start"))
    for depth in (30, 49):
        both, waste = SAW.cut(slotted, Cut("start", "bottom", 20, depth=depth))
        assert waste is None and len(both.slots) == 2 and both.laps == ()
        assert both.volume.item() == pytest.approx(300 * 60 * 40 - (20 + depth) * 0.5 * 60)
        assert "slots=2" in repr(both)


@pytest.mark.parametrize("cut, depth, options", [
    (Cut("start", "bottom", 20), 55, {}),  # Too deep.
    (Cut("start", "bottom", 20), 49.7, {}),  # Stops within the other slot.
    (Cut("start", "bottom", 22), 50, {}),  # The shoulder went past it.
    (Cut("start", "bottom", 20), 50, {"waste": "bottom"}),  # The kerf is on the wrong side.
])
def test_cuts_must_meet_neatly(cut, depth, options):
    slotted, _ = SAW.cut(make_board(), Cut("top", "start", 50, depth=20, waste="start"))
    with pytest.raises(ValueError, match="don't meet neatly.*into the top .* mm deep.*into the start 50 mm deep.*waste is the side"):
        SAW.cut(slotted, replace(cut, depth=depth, waste=options.get("waste")))


@pytest.mark.parametrize("cut, depth, options, changes, words", [
    (Cut("top", "start", 50), 40, {}, {}, "To go right through, leave the depth out"),
    (Cut("top", "start", 50), 0, {}, {}, "must stop before"),
    (Cut("top", "start", 0), 20, {}, {}, "leave wood on each side"),
    (Cut("top", "start", 50), 20, {"waste": "top"}, {}, "must be 'start' or 'end'"),
    (Cut("top", "reference_edge", 20), 20, {}, {}, "Long grooves aren't possible yet"),
    (Cut("top", "start", 50, angle=60), 20, {}, {}, "can't be at an angle"),
    (Cut("top", "end", 50), 20, {"waste": "end"}, {"end_angle": 45}, "square end"),
    (Cut("end", "bottom", 20), 299, {}, {"start_angle": 45, "length": 300}, "isn't enough board"),
])
def test_part_way_cuts_that_are_refused(cut, depth, options, changes, words):
    with pytest.raises(ValueError, match=words):
        TenonSaw(0.5, max_depth=500).cut(make_board(**changes), replace(cut, depth=depth, waste=options.get("waste") or cut.waste))


def test_each_end_has_one_lap():
    slotted, _ = SAW.cut(make_board(), Cut("top", "start", 50, depth=20, waste="start"))
    with pytest.raises(ValueError, match="already a cut like this at the start"):
        SAW.cut(slotted, Cut("top", "start", 30, depth=20, waste="start"))
    with pytest.raises(ValueError, match="don't make a lap.*from the top or the bottom"):
        SAW.cut(slotted, Cut("start", "reference_edge", 20, depth=50))
    part = l_shaped(make_board(), ("end", "top", 50, 20))
    with pytest.raises(ValueError, match="already a lap at the end"):
        SAW.cut(part, Cut("bottom", "end", 20, depth=5, waste="end"))
    deep = TenonSaw(0.5, max_depth=500)
    with pytest.raises(ValueError, match="isn't enough board"):
        deep.cut(part, Cut("start", "bottom", 20, depth=250))
    assert "laps=(Lap('end', 'top', length=50, depth=20),)" in repr(part)
    for board in (part, slotted):
        for saw in (SAW, BAND):
            with pytest.raises(ValueError, match="Cut it to size first"):
                saw.cut(board, Cut("top", "start", 100))


def test_each_saw_has_its_own_limits():
    board, shoulder, cheek = make_board(width=200), Cut("top", "start", 80), Cut("start", "bottom", 20)
    # The back of a tenon saw stops it at 70.
    assert SAW.advice(board, replace(cheek, depth=70)).worst is Practicality.GOOD
    with pytest.raises(ValueError, match="80 mm deep, but a tenon saw can only go 70 mm deep.*Make the lap smaller"):
        SAW.cut(board, replace(cheek, depth=80))
    # A band saw can, but the board stands on its edge, so its width must fit under the guides.
    with pytest.raises(ValueError, match="too thick for the band saw. Only 150 mm"):
        BAND.cut(board, replace(cheek, depth=80))
    narrow = make_board(width=150)
    assert saw_lap(narrow, ("start", "top", 80, 20), BAND)[1] is not None
    with pytest.raises(ValueError, match="too far from the end"):
        BAND.cut(make_board(length=1000), Cut("top", "start", 400, depth=20))
    assert [saw for saw, _ in rank_saws([SAW, BAND], narrow, replace(shoulder, depth=20))] == [SAW, BAND]
    assert [saw for saw, _ in rank_saws([SAW, BAND], narrow, replace(cheek, depth=50))] == [BAND, SAW]
    assert [saw for saw, _ in rank_saws([SAW, BAND], narrow, replace(cheek, depth=80))] == [BAND]
    assert TenonSaw(0.5, max_depth=200).advice(narrow, replace(cheek, depth=160)).worst is Practicality.HARD


# Standing a board up to saw into its end


@pytest.mark.parametrize("changes, at, depth, held", [
    ({}, 20, 50, True),
    ({"thickness": 19, "width": 38}, 9.5, 38, True),  # A 1x2.
    ({"thickness": 12, "width": 38}, 6, 38, True),
    ({"thickness": 11.5, "width": 38}, 6, 38, False),  # Wobbles: over 4 times its thickness sticks out.
    ({"length": 840}, 20, 50, True),
    ({"length": 841}, 20, 50, False),  # Reaches the floor.
    ({"length": 84}, 20, 50, False),  # Too little in the jaws.
    ({"thickness": 101}, 20, 50, False),  # Too thick for the jaws.
])
def test_boards_stand_in_the_jaws(changes, at, depth, held):
    board, cut, toolbox = make_board(**changes), Cut("start", "bottom", at, depth=depth), Toolbox(bench=Table(), other_benches=(FoldingWorkbench(),))
    if not held:
        with pytest.raises(ValueError, match="can't stand up firmly.*jaws of a folding workbench"):
            first_hold(board, cut, toolbox)
        return
    hold = first_hold(board, cut, toolbox)
    assert isinstance(hold.bench, FoldingWorkbench) and hold.upright == depth + 10 and hold.clamps == ()
    corners = stood_up(board, cut, hold).corners
    assert corners[:, 2].max().item() == pytest.approx(depth + 10)
    assert corners[:, 1].abs().max().item() == pytest.approx(board.thickness.item() / 2)


def test_only_jaws_can_hold_a_board_upright():
    with pytest.raises(ValueError, match="jaws of a folding workbench"):
        first_hold(make_board(), Cut("end", "bottom", 20, depth=50), Toolbox(bench=Table()))
    # The shoulder is held flat, in two places as usual.
    assert first_hold(make_board(), Cut("top", "start", 40, depth=20), Toolbox(bench=FoldingWorkbench())).pegs
    with pytest.raises(ValueError, match="on its edge yet"):
        first_hold(make_board(), Cut("far_edge", "start", 40, depth=20), Toolbox())
    both = make_board(thickness=f64([40.0, 10.0]))
    with pytest.raises(ValueError, match="stand up firmly"):  # Every design in a batch must be held.
        first_hold(both, Cut("end", "bottom", 5, depth=50), Toolbox())


# The maths


def test_lap_gradients():
    def shape(length, width, thickness, start, along, depth):
        part = l_shaped(Board(length, width, thickness, "pine", start_angle=start), ("end", "top", along, depth))
        placed = PlacedBoard(part)
        return part.volume, placed.every_face.corners, placed.solids

    assert torch.autograd.gradcheck(shape, tuple(f64(v).requires_grad_() for v in (30.0, 6.0, 4.0, 70.0, 5.0, 2.0)))


@pytest.mark.parametrize("into", SIDES)
def test_lap_batches(into):
    lengths, depths, widths = f64([[40.0], [50.0]]), f64([10.0, 15.0, 20.0]), f64([60.0, 70.0, 80.0])
    many = l_shaped(make_board(width=widths), ("end", into, lengths, depths))
    placed = PlacedBoard(many, (1, 2, 3), rotation("z", 30))
    for i in range(2):
        for j in range(3):
            one = l_shaped(make_board(width=widths[j]), ("end", into, lengths[i, 0], depths[j]))
            alone = PlacedBoard(one, (1, 2, 3), rotation("z", 30))
            torch.testing.assert_close(many.volume[i, j], one.volume)
            torch.testing.assert_close(placed.every_face.corners[i, j], alone.every_face.corners)
            torch.testing.assert_close(placed.solids[i, j], alone.solids)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("into", SIDES)
def test_a_mirrored_lap_is_a_mirror_image(axis, into):
    part = PlacedBoard(l_shaped(make_board(), ("end", into, 50, 15)), (10, 20, 30), rotation("x", 30) @ rotation("z", 70))
    mirrored = part.mirrored(axis, at=5)
    expected = part.every_face.corners.flatten(0, 1).clone()
    expected[:, "xyz".index(axis)] = 10 - expected[:, "xyz".index(axis)]
    found = mirrored.every_face.corners.flatten(0, 1)
    apart = (expected[:, None] - found).norm(dim=-1)
    assert apart.amin(0).max() < 1e-9 and apart.amin(1).max() < 1e-9
    swapped = {"top": "bottom", "bottom": "top"}.get(into, into)
    assert mirrored.board.laps[0].into == swapped and mirrored.board.made_by.faces[1] == OPPOSITE[swapped]
    # It is a mirror image all the way back to the plain board.
    def first(board):
        return first(board.made_by.inputs[0]) if board.made_by else board

    assert mirrored.board.made_by.inputs[0].slots[0].into == swapped and first(mirrored.board) is first(part.board)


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
    part = PlacedBoard(l_shaped(make_board(), ("end", "top", 50, 20)))
    assert _depth(part, f64(point), f64([float(d) for d in direction])).item() == pytest.approx(expected)


def test_depth_past_laps_has_gradients_and_batches():
    turn = rotation("z", 90)

    def depth(x, lap_length, lap_depth):
        part = PlacedBoard(l_shaped(make_board(), ("end", "top", lap_length, lap_depth)), rotation=turn)
        return _depth(part, torch.stack((f64(-30.0), x, f64(10.0))), f64([0.0, -1.0, 0.0])), _depth(part, torch.stack((f64(-30.0), x, f64(0.0))), f64([0.0, 0.0, 1.0]))

    assert torch.autograd.gradcheck(depth, tuple(f64(v).requires_grad_() for v in (280.0, 50.0, 20.0)))
    many = PlacedBoard(l_shaped(make_board(), ("end", "top", 50, f64([10.0, 20.0]))))
    assert _depth(many, f64([270.0, 30, 0]), f64([0.0, 0, 1])).tolist() == [30, 20]


def test_projects_refuse_laps_until_they_can_be_explained():
    part, project = l_shaped(make_board(), ("end", "top", 50, 20)), Project("Test")
    with pytest.raises(ValueError, match="no instructions for cutting one.*Lay one board on the other"):
        project.add_stock("board", part)
    with pytest.raises(ValueError, match="no instructions"):
        project.place("leg", part, (0, 0, 0))


def test_an_l_shaped_board_is_drawn_without_its_lap():
    part = PlacedBoard(l_shaped(make_board(), ("end", "top", 50, 20)), (5, 5, 5))
    mesh = board_item(part).mesh
    assert volume_inside(torch.cat((mesh.triangles, mesh.triangles[:, 2:]), 1)).item() == pytest.approx(part.board.volume.item())
    plain = PlacedBoard(make_board())
    assert len(board_item(plain).mesh.triangles) == 12
