"""Jobs, which say what must result, and the cutting lists and tasks that are made of them."""

from dataclasses import replace

import pytest
import torch

from woodtorch import Board, Project, missing_tools
from woodtorch.cutting_list import Batch, Section, plan_cuts
from woodtorch.cuts import Practicality
from woodtorch.jobs import Bore, ByHand, Drive, Fixing, Kit, Picture, SawAcross, SawNotch, Spot, choose, lacking, near
from woodtorch.project import Task, cutting_task
from woodtorch.tools import Chisel, Clamp, Drill, DrillBits, DrillDriver, FoldingWorkbench, MitreSaw, Screwdriver, Table, TenonSaw, Toolbox

TABLE = Toolbox(bench=Table(), clamp=Clamp(count=2), drill=DrillDriver(), bits=DrillBits())
BATTEN = Board(900, 38, 19, "pine")


def kit(**more):
    return Kit(replace(TABLE, **more), TenonSaw(1.0))


def test_the_best_way_that_the_tools_allow_is_chosen():
    job = SawAcross(BATTEN, 300, "the rail")
    assert "mitre_saw" not in choose(job, kit()).tools and "saw" in choose(job, kit()).tools
    assert choose(job, kit(mitre_saw=MitreSaw(2.0))).tools == ("tape", "pencil", "bench", "mitre_saw")
    assert "ruler" in choose(job, kit(square=None)).tools
    assert "clamp" not in choose(job, kit(bench=FoldingWorkbench())).tools  # Its jaws hold the wood.


def test_what_is_lacking_is_the_least_to_get():
    job = SawAcross(BATTEN, 300, "the rail")
    assert lacking(job, kit()) == []
    assert lacking(job, kit(square=None, ruler=None)) == [("square", "ruler")]
    assert lacking(job, kit(clamp=Clamp(count=1))) == [("clamp",)]
    assert choose(job, kit(clamp=Clamp(count=1))) is None
    # The square or the ruler will do, but there is no way without the tape.
    assert lacking(job, kit(tape=None, square=None, ruler=None)) == [("tape",), ("square", "ruler")]


def test_a_short_piece_is_never_trapped_in_a_mitre_saw():
    short, long = SawAcross(Board(95, 38, 19, "pine"), 50, "the block"), SawAcross(BATTEN, 50, "the block")
    assert "mitre_saw" in choose(long, kit(mitre_saw=MitreSaw(2.0))).tools  # Its clamp holds the other side of the cut.
    assert "mitre_saw" not in choose(short, kit(mitre_saw=MitreSaw(2.0))).tools


def test_a_piece_that_is_too_short_to_hold_is_refused():
    with pytest.raises(ValueError, match="too short to hold while it is sawn. Cut it from a longer length"):
        SawAcross(Board(44, 38, 19, "pine"), 22, "the block").techniques(kit())


@pytest.mark.parametrize("end", ["start", "end"])
@pytest.mark.parametrize("into", ["reference_edge", "far_edge", "top", "bottom"])
def test_a_notch_is_sawn_as_two_cuts_and_keeps_its_size(end, into):
    job = SawNotch(Board(338, 38, 19, "pine"), end, into, 38, 9)
    (lap,) = job._notched().laps
    assert (lap.length, lap.depth) == (torch.tensor(38.0, dtype=torch.float64), torch.tensor(9.0, dtype=torch.float64))
    for tools in (kit(), kit(chisel=Chisel())):
        way = choose(job, tools)
        assert [move.verb for move in way.moves] == ["Mark", "Draw", "Mark", "Hold it", "Saw", "Hold it", "Saw", "Tidy"]
        said = " ".join(move.says for move in way.moves)
        # Each face is called what it is, whichever way the board is turned.
        assert ("both edges" in said and "on its front edge" in said) if into in ("top", "bottom") else ("both sides" in said and "on its side" in said)
        assert "38 mm" in said and "9 mm" in said and ("chisel" in way.tools) == ("chisel" in tools)


def test_holes_need_big_enough_bits():
    job = Bore("Drill", "Through the rail.", sizes=((6.0, 32.0),))
    assert "32 mm deep" in choose(job, kit()).moves[0].says
    small = DrillBits()
    small.largest = 5.0
    assert choose(job, kit(bits=small)) is None and lacking(job, kit(bits=small)) == [("bits",)]
    assert lacking(job, kit(bits=None)) == [("bits",)]
    assert "Countersink" in choose(replace(job, sink=True), kit()).moves[0].says and "Countersink" not in choose(job, kit()).moves[0].says


def test_long_screws_are_driven_by_power_if_possible_and_short_ones_by_hand():
    long, short = (Drive("Screw", "Here.", screws=((4.0, size, 2),)) for size in (40.0, 16.0))
    both, by_hand, powered = kit(screwdriver=Screwdriver()), kit(drill=Drill(), screwdriver=Screwdriver()), kit(screwdriver=None)
    assert choose(long, both).tools == ("driver",) and choose(short, both).tools == ("screwdriver",)
    assert choose(long, by_hand).tools == choose(short, by_hand).tools == ("screwdriver",)
    assert choose(short, powered).tools == ("driver",)
    assert choose(long, kit(drill=Drill(), screwdriver=None)) is None


def test_a_mitre_saw_refuses_what_it_cannot_reach():
    saw = MitreSaw(2.0)
    assert saw.advice(BATTEN, 300).worst is Practicality.GOOD
    assert "too big" in saw.advice(Board(900, 200, 19, "pine"), 300).reason
    assert "45 degrees" in saw.advice(BATTEN, 300, angle=30.0).reason
    kept, rest = saw.cut(BATTEN, 300)
    assert (kept.length + rest.length + 2.0).item() == pytest.approx(900)


# Cutting lists.


def test_offcuts_are_used_before_new_lengths():
    sections = [Section("one", "1x2", (Batch("Rail", 1, 600.0),)), Section("two", "1x2", (Batch("Post", 2, 300.0),))]
    one, two = plan_cuts(sections, {"1x2": 1300.0}, kerf=3.0, trim=10.0)
    assert (one.new_bars, two.new_bars) == (1, 0)
    assert one.bars[0].left == 1300 - 10 - 600 - 3 and two.bars[0].left == one.bars[0].left - 2 * 303
    assert two.bars[0].number == 1 and not two.bars[0].is_new


def test_every_piece_fits_with_its_saw_cuts():
    sections = [Section(str(i), "1x2", (Batch("A", 3, 410.0), Batch("B", 2, 295.0), Batch("C", 1, 120.0))) for i in range(4)]
    used = {}
    for cuts in plan_cuts(sections, {"1x2": 1800.0}, kerf=3.0, trim=10.0):
        assert sum(len(bar.pieces) for bar in cuts.bars) == 6
        for bar in cuts.bars:
            used[bar.number] = used.get(bar.number, 0) + sum(length + 3 for _, length in bar.pieces)
    assert all(length <= 1800 - 10 + 3 for length in used.values())  # The last cut of a length may meet its end.


def test_a_piece_longer_than_the_wood_is_refused():
    with pytest.raises(ValueError, match="2500 mm, but only 2390 mm of each 2400 mm length.*Buy longer lengths"):
        plan_cuts([Section("rails", "1x2", (Batch("Rail", 1, 2500.0),))], {"1x2": 2400.0}, kerf=3.0, trim=10.0)


# Tasks.


def small_project(**sizes):
    """One batten, cut in two and laid side by side."""
    project = Project("Two sticks", TABLE)
    project.saw = TenonSaw(1.0)
    project.add_stock("1x2", Board(900, 38, 19, "pine"), 1)
    stick = project.make("Stick", Board(300, 38, 19, "pine"), sizes.get("made", 2))
    for i in range(2):
        project.place(f"stick {i}", stick, (0, i * 38.0, 0))
    return project


def cut_sticks(project):
    (cuts,) = plan_cuts([Section("sticks", "1x2", (Batch("Stick", 2, 300.0),))], {"1x2": 900.0}, kerf=3.0, trim=10.0)
    return cutting_task("cut", "Cut two sticks", cuts, project.kit, whole=Board(900, 38, 19, "pine"), called="1x2", kerf=3.0, makes=("Stick",))


def test_a_task_must_make_every_piece():
    project = small_project()
    with pytest.raises(ValueError, match="No task says how to make 'Stick'"):
        project.check()
    project = small_project(made=3)
    project.do(cut_sticks(project))
    with pytest.raises(ValueError, match="'Stick' is made 3 times but used 2 times"):
        project.check()


def test_tasks_are_checked_as_they_are_added():
    project = small_project()
    project.do(cut_sticks(project))
    with pytest.raises(ValueError, match="already a task called 'cut'"):
        project.do(cut_sticks(project))
    with pytest.raises(ValueError, match="already a piece called 'Stick'"):
        project.make("Stick", Board(300, 38, 19, "pine"))
    with pytest.raises(ValueError, match="must say how to repeat it"):
        Task("glue", "Glue", (), ByHand("Check", "It is flat."), times=2)


def test_a_cutting_task_says_what_comes_from_each_length():
    project = small_project()
    task = cut_sticks(project)
    assert task.table == (("Length 1 (new)", "2 × Stick 300 mm. Keep the 284 mm left"),)
    assert task.cuts == (Batch("Stick", 2, 300.0),) and task.stock == ("1x2 1",)
    assert not missing_tools(project)


def test_only_the_tools_that_someone_owns_count():
    project = small_project()
    project.do(cut_sticks(project))
    (missing,) = missing_tools(project, {"bench", "clamp", "tape", "pencil", "square"})
    assert missing.tools == ("tenon saw",) and missing.steps == ("Cut two sticks",)


def test_where_a_tool_goes_is_plain_data():
    assert Spot((1.0, 2.0, 3.0)).away == (0.0, 0.0, 1.0)


def test_holes_and_screws_are_drawn_where_they_go():
    screws = [Fixing((x, 0.0, 19.0), (0.0, 0.0, -1.0), 4.0, 30.0) for x in (20.0, 80.0, 140.0)]
    look = Picture(busy=("rail",))
    hole = Bore.at("Drill", "Make three holes.", look, screws, ((2.5, 28.0), (4.0, 19.0)), sink=True, also=("clamp",))
    assert hole.picture.spots["drill"].point == (20.0, 0.0, 19.0) and hole.picture.spots["drill"].away == (0.0, 0.0, 1.0)
    assert hole.picture.marks == ((80.0, 0.0, 19.0), (140.0, 0.0, 19.0)) and hole.picture.busy == ("rail",)
    assert set(choose(hole, kit()).tools) == {"drill", "bits", "clamp"}
    drive = Drive.at("Screw", "Drive them.", look, screws)
    assert drive.screws == ((4.0, 30.0, 3),) and drive.picture.screws[0] == ((20.0, 0.0, 40.0), (0.0, 0.0, -1.0), 4.0, 30.0)
    assert Drive.at("Screw", "Drive them.", look, screws, count=12).screws == ((4.0, 30.0, 12),)
    assert look == look and not look.marks and not look.screws  # The picture that they started from is as it was.


def test_a_picture_can_be_framed_closely_round_a_point():
    assert {tuple(one) for one in near((10.0, 0.0, 5.0), 5.0)} == {(x, y, z) for x in (5.0, 15.0) for y in (-5.0, 5.0) for z in (0.0, 10.0)}
