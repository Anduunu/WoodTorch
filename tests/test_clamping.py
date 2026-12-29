"""Glued joints must be clamped, so a design where that is impossible is refused."""

import pytest
import torch

from woodtorch import Board, Clamp, Glue, Project, QuickClamp, Screw, Table, TenonSaw, Toolbox, instructions_html, missing_tools, rotation
from woodtorch.clamping import Solid, find_spot
from woodtorch.guides import make_cards, tool_item
from woodtorch.mesh import vector
from woodtorch.tools import CLAMPS


def f64(value):
    return torch.tensor(value, dtype=torch.float64)


def batten_on_panel(y, *, glue=True, at=None, width=40, benches=None):
    """A short batten lying on a wide panel, with its middle ``y`` from the front edge."""
    project, saw = Project("Panel", benches), TenonSaw(0.5)
    panel, _ = project.cut(saw, project.add_stock("panel board", Board(1200, 600, 20, "pine")), 1000, name="panel")
    batten, _ = project.cut(saw, project.add_stock("batten board", Board(900, width, 20, "pine")), 200, name="batten")
    project.place("panel", panel, (0, 0, 0))
    project.place("batten", batten, (400, y - width / 2, 20))
    screws = {"screw": Screw(35, 4), "at": [(x, y, 20) for x in at]} if at else {}
    project.join("batten", "panel", glue=Glue() if glue else None, **screws)
    return project


def actions(project):
    *_, (_, card) = make_cards(project)
    return {action.name: action for action in card.actions}


def test_a_joint_out_of_reach_can_not_be_glued():
    batten_on_panel(60)
    with pytest.raises(ValueError, match="A clamp can't reach the glued joint between 'batten' and 'panel'.*slippery"):
        batten_on_panel(300)
    batten_on_panel(300, glue=False, at=[450, 550])  # Screws alone don't slide.


def test_a_refused_joint_leaves_the_project_unchanged():
    project = batten_on_panel(300, glue=False, at=[450])
    project.place("lid", project.parts["batten"].board, (400, 280, -20))
    with pytest.raises(ValueError, match="A clamp can't reach"):
        project.join("lid", "panel", glue=Glue())
    assert len(project.joins) == 1


def test_wood_that_is_too_tall_can_not_be_clamped():
    project, saw = Project("Table"), TenonSaw(0.5)
    board = project.add_stock("board", Board(2000, 90, 20, "pine"))
    leg, board = project.cut(saw, board, 700, name="leg")
    top, _ = project.cut(saw, board, 400, name="top")
    project.place("leg", leg, (20, 0, 0), rotation("y", -90))
    project.place("top", top, (0, 0, 700))
    with pytest.raises(ValueError, match="less than 450 mm thick"):
        project.join("top", "leg", glue=Glue())


def test_a_clamp_must_reach_in_every_design_of_a_batch():
    batten_on_panel(f64([50.0, 60.0]))
    with pytest.raises(ValueError, match="A clamp can't reach"):
        batten_on_panel(f64([60.0, 300.0]))


def test_other_wood_can_be_in_the_way():
    area = f64([[0, 0, 0], [40, 0, 0], [40, 40, 0], [0, 40, 0]])

    def block(x, y, wide, deep, low, high):
        return Solid(f64([[x, y], [x + wide, y], [x + wide, y + deep], [x, y + deep]]), low, high)

    pieces = [block(0, 0, 40, 40, -20, 0), block(0, 0, 40, 40, 0, 20)]
    spot = find_spot(area, 20, -20, pieces)
    assert spot.gap == 40 and spot.inwards.tolist() == [0, 1, 0]  # From the front if it can.
    front = block(-200, -60, 400, 20, -200, 200)
    assert find_spot(area, 20, -20, [*pieces, front]).inwards.tolist() != [0, 1, 0]
    walls = [front, block(-200, 80, 400, 20, -200, 200), block(-60, -40, 20, 120, -200, 200), block(80, -40, 20, 120, -200, 200)]
    assert find_spot(area, 20, -20, [*pieces, *walls]) is None


def test_the_drill_is_kept_clear_of_the_whole_clamp():
    # With screws well apart, the clamp goes between them and stays on for both.
    project = batten_on_panel(60, at=[420, 580])
    done = actions(project)
    assert list(done) == ["Line up", "Mark", "Glue", "Press", "Clamp", "Drill", "Screw", "Check"]
    assert "at each mark" in done["Drill"].caption
    assert done["Screw"].caption.endswith("Then take the clamp off.")


def test_a_screw_under_the_clamp_goes_in_last():
    # The clamp comes from the front, so its arm passes over the nearer screw.
    project, saw = Project("Cleat"), TenonSaw(0.5)
    side, _ = project.cut(saw, project.add_stock("side board", Board(900, 184, 20, "pine")), 600, name="side")
    cleat, _ = project.cut(saw, project.add_stock("cleat board", Board(900, 40, 40, "pine")), 184, name="cleat")
    project.place("cleat", cleat, (300, 0, 0), rotation("z", 90))
    project.place("side", side, (0, 0, 40))
    project.join("side", "cleat", glue=Glue(), screw=Screw(45, 4), at=[(280, 40, 40), (280, 144, 40)])
    done = actions(project)
    assert "at mark 2, clear of the clamp" in done["Drill"].caption
    assert "Then take the clamp off, and drill and screw the other mark." in done["Screw"].caption


def test_a_joint_with_no_room_to_drill_waits_for_the_glue():
    done = actions(batten_on_panel(60, at=[500]))  # Here there is room further along the batten.
    assert "no room" not in done["Clamp"].caption and "at the mark" in done["Drill"].caption
    small = Project("Lap")
    saw = TenonSaw(0.5)
    piece, _ = small.cut(saw, small.add_stock("board", Board(900, 40, 20, "pine")), 300, name="piece", times=2)
    small.place("lower", piece, (0, 0, 0))
    small.place("upper", piece, (40, 0, 20), rotation("z", 90))
    small.join("upper", "lower", glue=Glue(), screw=Screw(35, 4), at=[(20, 20, 20)])
    done = actions(small)
    assert "leave it until the glue sets" in done["Clamp"].caption
    assert "clamp" not in done["Drill"].caption + done["Screw"].caption


def test_glue_alone_stays_clamped_until_it_is_dry():
    done = actions(batten_on_panel(60))
    assert "Leave it on until the glue is dry." in done["Clamp"].caption


def test_screws_alone_are_not_clamped():
    assert "Clamp" not in actions(batten_on_panel(300, glue=False, at=[450]))


def test_gluing_without_a_clamp_stops_the_instructions():
    with pytest.raises(ValueError, match="This needs an F-clamp"):
        instructions_html(batten_on_panel(60, benches=Toolbox(clamp=None)))


def test_the_reach_is_about_right():
    batten_on_panel(Clamp.reach - 5, width=20)
    with pytest.raises(ValueError, match="A clamp can't reach"):
        batten_on_panel(Clamp.reach + 30, width=20)


# Kinds of clamp.


def top_on_post(toolbox=None, height=200):
    """A short rail lying on the end of a post. A clamp must go around both."""
    project, saw = Project("Post", toolbox), TenonSaw(0.5)
    post, _ = project.cut(saw, project.add_stock("post board", Board(900, 90, 45, "pine")), height, name="post")
    top, _ = project.cut(saw, project.add_stock("top board", Board(900, 90, 45, "pine")), 300, name="top")
    project.place("post", post, (45, 0, 0), rotation("y", -90))
    project.place("top", top, (0, 0, height))
    project.join("top", "post", glue=Glue())
    return project


@pytest.mark.parametrize("clamp", CLAMPS, ids=lambda clamp: clamp.name)
def test_clamps_match_their_models(clamp):
    points = tool_item(clamp, vector(0, 0, 0)).mesh.points
    low, high = points.amin(0), points.amax(0)
    assert -low[0] == pytest.approx(clamp.back, abs=1) and high[0] == pytest.approx(clamp.pad, abs=1)
    bar = points[(points[:, 0] < -clamp.reach + 0.1) & (points[:, 0] > -clamp.bar_back - 0.1)]
    assert bar[:, 2].max() == pytest.approx(clamp.bar_length, abs=1)
    assert clamp.bar_length > clamp.opens  # Its jaw stays on the bar when it is wide open.


def test_each_joint_uses_the_first_clamp_that_fits():
    small, big = Clamp(), QuickClamp(opens=300)
    project = top_on_post(Toolbox(clamp=small, other_clamps=(big,)))
    assert project.joins[0].clamps == (big,) and not missing_tools(project)
    *_, (_, card) = make_cards(project)
    assert "300 mm quick-release clamp" in [tool.name for tool in card.tools]
    assert top_on_post(Toolbox(clamp=small, other_clamps=(big,)), height=60).joins[0].clamps == (small,)
    assert top_on_post(Toolbox(clamp=big, other_clamps=(small,)), height=60).joins[0].clamps == (big,)


@pytest.mark.parametrize("height, tools", [
    (200, ("300 mm quick-release clamp", "450 mm quick-release clamp")), (350, ("450 mm quick-release clamp",)),
])
def test_a_clamp_that_is_too_small_is_not_enough(height, tools):
    project = top_on_post(height=height)
    (missing,) = missing_tools(project)
    assert missing.job == "clamp" and missing.tools == tools and "no clamp that you have can reach" in str(missing)
    with pytest.raises(ValueError, match="no clamp that you have can reach"):
        instructions_html(project)


def test_a_very_small_clamp_is_not_enough_either():
    (missing,) = missing_tools(top_on_post(Toolbox(clamp=QuickClamp(opens=50)), height=60))
    assert missing.tools == tuple(clamp.name for clamp in CLAMPS) and "no clamp that you have can reach" in str(missing)


def test_wood_is_held_on_a_bench_by_a_clamp_that_opens_wide_enough():
    small, big = Clamp(), QuickClamp(opens=300)
    box = Toolbox(clamp=small, other_clamps=(big,))
    assert box.clamp_for(140) is small and box.clamp_for(141) is big
    assert box.clamp_for(900) is small and Toolbox(clamp=None).clamp_for(50) is None


def test_a_quick_clamp_is_named_after_its_size():
    assert QuickClamp(opens=600).name == "600 mm quick-release clamp"
    with pytest.raises(ValueError, match="widest opening must be more than zero"):
        QuickClamp(opens=0)


# How many clamps someone has.


def shelf_on_cleats(*clamps, screws=True, bench=None):
    """A shelf resting on a cleat at each end, so that two joints are glued at once."""
    toolbox = Toolbox(clamp=clamps[0], other_clamps=clamps[1:], **({"bench": bench} if bench else {}))
    project, saw = Project("Shelf", toolbox), TenonSaw(0.5)
    shelf, _ = project.cut(saw, project.add_stock("shelf board", Board(1200, 140, 20, "pine")), 700, name="shelf")
    cleat, _ = project.cut(saw, project.add_stock("cleat board", Board(900, 38, 38, "pine")), 140, name="cleat", times=2)
    project.place("shelf", shelf, (0, 0, 38))
    project.place("left cleat", cleat, (38, 0, 0), rotation("z", 90))
    project.place("right cleat", cleat, (700, 0, 0), rotation("z", 90))
    how = {"screw": Screw(45, 4), "at": [(x, y, 38) for x in (19, 681) for y in (30, 110)]} if screws else {}
    project.join("shelf", ["left cleat", "right cleat"], glue=Glue(), **how)
    return project


def last_card(project):
    *_, (_, card) = make_cards(project)
    return card


def test_two_clamps_hold_both_joints_at_once():
    clamp = Clamp(count=2)
    card = last_card(shelf_on_cleats(clamp))
    assert card.clamps == (clamp, clamp) and "Move" not in [action.name for action in card.actions]


def test_one_clamp_holds_each_joint_in_turn():
    clamp = Clamp(count=1)
    project = shelf_on_cleats(clamp)
    card = last_card(project)
    done = {action.name: action for action in card.actions}
    assert card.clamps == (clamp,) and not missing_tools(project)
    assert list(done) == ["Line up", "Mark", "Glue", "Press", "Clamp", "Drill", "Screw", "Move", "Check"]
    assert done["Clamp"].caption.startswith("Clamp one joint, so that nothing can slide.")
    assert "clear of the clamp" in done["Drill"].caption and "off" not in done["Screw"].caption
    assert done["Move"].caption.startswith("Move the clamp to the other joint. Drill and screw mark")
    # Both screws fit beside the clamp each time, so none are left for afterwards.
    text = done["Drill"].caption + done["Move"].caption
    assert "marks 1 and 2" in text and "marks 3 and 4" in text and text.endswith("Then take the clamp off.")


def test_one_each_of_two_kinds_of_clamp_are_used_together():
    small, big = Clamp(count=1), QuickClamp(opens=300, count=1)
    card = last_card(shelf_on_cleats(small, big))
    assert set(card.clamps) == {small, big} and {small, big} <= set(card.tools)
    # Two alike are easier, if there are enough of them.
    pair = QuickClamp(opens=300, count=2)
    assert shelf_on_cleats(small, pair).joins[0].clamps == (pair, pair)


def test_glue_alone_needs_a_clamp_for_each_joint():
    (missing,) = missing_tools(shelf_on_cleats(Clamp(count=1), screws=False))
    assert str(missing).startswith("This needs another F-clamp, 300 mm") and "two joints have to be held at once" in str(missing)
    assert not missing_tools(shelf_on_cleats(Clamp(count=1), QuickClamp(opens=300, count=1), screws=False))


def test_wood_is_held_on_a_table_by_no_more_clamps_than_there_are():
    def most(count):
        return max(len(card.clamps) for _, card in make_cards(shelf_on_cleats(Clamp(count=count), bench=Table()))[:-1])

    assert (most(1), most(2), most(3)) == (1, 2, 2)


@pytest.mark.parametrize("count", [0, -1, 1.5])
def test_there_must_be_a_whole_number_of_clamps(count):
    with pytest.raises(ValueError, match="whole number, and at least 1"):
        Clamp(count=count)
