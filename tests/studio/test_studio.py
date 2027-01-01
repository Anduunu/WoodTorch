import json
import struct
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote

import pytest
import torch

from woodtorch import Board, PlacedBoard, TenonSaw, build_project, plan_text
from woodtorch.cuts import Cut
from woodtorch_studio import EXAMPLE, EXAMPLE_DESIGNS, scene, supplies, tool_shelf
from woodtorch_studio.assistants import Assistant, ClaudeCode, Reply
from woodtorch_studio.assistants.claude_code import claude_code
from woodtorch_studio.mcp import GUIDE
from woodtorch_studio.server import StudioServer, usual_workshop
from woodtorch_studio.workspace import Workspace
from woodtorch.tools import MODELS, FoldingWorkbench


@pytest.fixture
def workspace(tmp_path):
    return Workspace(tmp_path)


@pytest.fixture
def shelves(workspace):
    workspace.do("load_example")
    return workspace


class Echo(Assistant):
    def __init__(self):
        self.heard = []

    def reply(self, message, mcp_url, careful=False):
        self.heard.append(message)
        self.careful = careful
        yield Reply("doing", "Thinking")
        yield Reply("text", "Hello ")
        if message == "break":
            raise RuntimeError("Out of pencils.")
        yield Reply("text", "there")

    def forget(self):
        self.heard = []


@pytest.fixture
def server(workspace):
    server = StudioServer(workspace, Echo(), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask(server, method, path, body=None, **headers):
    connection = HTTPConnection("127.0.0.1", server.port, timeout=60)
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    connection.request(method, path, data, {name.replace("_", "-"): value for name, value in headers.items()})
    response = connection.getresponse()
    return response.status, response.read()


def rpc(server, method, params=None):
    status, body = ask(server, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    assert status == 200
    return json.loads(body)["result"]


# The room.


def test_starts_as_an_empty_corner_with_thick_walls(workspace):
    view = workspace.view()
    assert view["room"]["wall"] == 300
    assert view["design"] is None
    assert [item["group"] for item in view["items"]] == ["floor", "wall", "wall"]


def test_an_alcove_changes_the_wall_and_can_be_clicked(workspace):
    workspace.do("add_space", {"wall": "back", "width": 700, "height": 900, "depth": 200})
    wall = next(item for item in workspace.view()["items"] if item["name"] == "back wall")
    assert "0" in wall["owners"] and "" in wall["owners"]
    corners = torch.tensor(wall["triangles"]).view(-1, 3, 3)
    inside = corners[[owner == "0" for owner in wall["owners"]]]
    assert inside[..., 1].max() == 1600


def test_walls_are_drawn_without_holes(workspace):
    workspace.do("add_space", {"wall": "right", "width": 500, "height": 900, "depth": 200})
    workspace.do("add_space", {"wall": "right", "width": 300, "height": 500, "depth": 300, "up": 600})
    wall = next(item for item in workspace.view()["items"] if item["name"] == "right wall")
    corners = torch.tensor(wall["triangles"], dtype=torch.float64).view(-1, 3, 3)
    area = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]).norm(dim=-1).sum() / 2
    # Front and back, less the hole that goes through, then the rim, then insides.
    flat = 2 * (1400 * 2200 - 300 * 500)
    rim = 2 * (1400 + 2200) * 300
    window = 2 * (300 + 500) * 300  # Seen from inside, all of its sides are wall.
    alcove = 2 * (500 + 900) * 200
    # Where the window passes through the alcove, the alcove has already cut its sides.
    shared = 2 * 300 * 200 + 300 * 200  # Its sides from z = 600 to 900, and its bottom.
    gap = 300 * 200  # The alcove's top is missing where the window goes through it.
    assert area.item() == pytest.approx(flat + rim + window + alcove - shared - gap)


def test_resizing_the_room_keeps_things_near_the_corner(shelves):
    shelves.do("add_shape", {"kind": "box", "width": 100, "depth": 100, "height": 100, "x": 1500, "y": 1000})
    shelves.do("set_room", {"width": 3000, "depth": 2000})
    view = shelves.view()
    assert (view["shapes"][0]["x"], view["shapes"][0]["y"]) == (2500, 1600)
    assert view["design"]["high"][1] == pytest.approx(2000)
    assert not view["problems"]


@pytest.mark.parametrize("name, arguments, message", [
    ("add_shape", {"kind": "box", "width": -1, "height": 5}, "more than 0"),
    ("add_shape", {"kind": "ball", "width": 1, "height": 5}, "one of: box"),
    ("add_shape", {"kind": "box", "width": True, "height": 5}, "must be a number"),
    ("add_shape", {"kind": "box", "width": float("nan"), "height": 5}, "ordinary number"),
    ("add_shape", {"kind": "box", "width": 5}, "'height' is missing"),
    ("add_shape", {"kind": "box", "width": 5, "height": 5, "colour": "red"}, "no field called 'colour'"),
    ("add_space", {"wall": "back", "width": 5, "height": 5, "depth": 301}, "deeper than the wall"),
    ("change_thing", {"name": "Moon", "x": 1}, "nothing called 'Moon'"),
    ("set_room", {"width": 0}, "more than 0"),
    ("jump", {}, "no action"),
])
def test_impossible_changes_are_refused_and_change_nothing(workspace, name, arguments, message):
    before = workspace.view()
    with pytest.raises(ValueError, match=message):
        workspace.do(name, arguments)
    assert workspace.view() == before


def test_undo_and_redo(workspace):
    workspace.do("add_shape", {"kind": "cylinder", "width": 50, "height": 900})
    workspace.do("change_thing", {"name": "Cylinder", "new_name": "Pipe", "width": 80})
    assert workspace.view()["shapes"][0]["depth"] == 80
    workspace.do("undo")
    assert workspace.view()["shapes"][0]["name"] == "Cylinder"
    workspace.do("undo")
    assert not workspace.view()["shapes"] and not workspace.view()["undo"]
    workspace.do("redo")
    workspace.do("redo")
    assert workspace.view()["shapes"][0]["name"] == "Pipe"
    workspace.do("remove_thing", {"name": "Pipe"})
    assert not workspace.view()["redo"]


def test_work_is_saved(shelves, tmp_path):
    shelves.do("add_tool", {"kind": "drill", "name": "Old drill", "sizes": {"length": 180}})
    again, before = Workspace(tmp_path).view(), shelves.view()
    for view in (again, before):
        for changing in ("version", "undo"):
            del view[changing]
    assert again == before


def test_a_damaged_file_is_not_overwritten(tmp_path):
    (tmp_path / "workspace.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Can't read the saved work"):
        Workspace(tmp_path)
    assert (tmp_path / "workspace.json").read_text(encoding="utf-8") == "{"


# The design.


def test_the_example_stands_against_the_back_wall(shelves):
    view = shelves.view()
    assert not view["problems"] and not view["to_do"] and not view["advice"]
    assert view["design"]["high"][1] == pytest.approx(1400)
    assert view["design"]["low"][2] == pytest.approx(0)
    assert view["design"]["parts"]["lower shelf"]["letter"] == "E"


def test_clashes_are_explained_once_for_each_thing(shelves):
    shelves.do("move_design", {"back": 1450})
    (problem,) = shelves.view()["problems"]
    assert "into the back wall. Move it forward by 50 mm" in problem["text"] and len(problem["parts"]) > 1
    with pytest.raises(ValueError, match="Fix this first"):
        shelves.make_booklet()
    shelves.do("add_space", {"wall": "back", "width": 700, "height": 900, "depth": 100})
    assert not shelves.view()["problems"]


def test_the_same_advice_is_given_once(shelves):
    plan = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for join in plan["joins"]:
        if join.get("screw"):
            join["screw"] = {**join["screw"], "length": 25}
    shelves.do("save_design", {"plan": plan})
    advice = shelves.view()["advice"]
    assert any("more like it" in one for one in advice)
    assert len({one.split(": ", 1)[1] for one in advice}) == len(advice)


def test_boards_in_the_same_place_are_noticed(shelves):
    plan = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    plan["parts"][-1]["position"][2] = "lower_shelf_height - thickness + 5"
    plan["joins"] = plan["joins"][:3]
    result = shelves.do("save_design", {"plan": plan})
    assert "“lower shelf” and “upper shelf” pass through each other by 15 mm" in result
    assert "STILL TO DO" in result


def test_a_design_against_the_right_wall_stays_there(shelves):
    shelves.do("move_design", {"middle": 1700})
    shelves.do("change_sizes", {"sizes": {"width": 800}})
    view = shelves.view()
    assert view["design"]["high"][0] == pytest.approx(2000)
    assert not view["problems"]
    assert "slope" not in [size["name"] for size in view["design"]["sizes"]]


def test_a_broken_plan_keeps_the_last_design(shelves):
    before = shelves.view()
    with pytest.raises(ValueError, match="Cut 1"):
        shelves.do("change_sizes", {"sizes": {"height": 9000}})
    assert shelves.view() == before


def test_the_guide_describes_turns_correctly():
    length, width, thickness = 500, 90, 20
    rows = [line for line in GUIDE.splitlines() if line.startswith("- ") and "Fills x" in line]
    assert len(rows) == 6
    amounts = {"length": length, "width": width, "thickness": thickness}
    for row in rows:
        turns = json.loads(row[2:].split("]:")[0] + "]") if row.startswith("- [[") else []
        plan = {
            "name": "Test", "boards": [{"name": "b", "length": 1000, "width": width, "thickness": thickness}],
            "cuts": [{"board": "b", "piece": "p", "length": length}],
            "parts": [{"name": "p", "piece": "p", "position": [0, 0, 0], "turns": turns}],
        }
        corners = build_project(plan).parts["p"].corners
        for axis, said in enumerate(row.split("Fills ")[1].rstrip(".").split(", ")):
            _, sign, size = said.split()
            low, high = (0, amounts[size]) if sign == "+" else (-amounts[size], 0)
            assert corners[:, axis].min().item() == pytest.approx(low, abs=1e-6), row
            assert corners[:, axis].max().item() == pytest.approx(high, abs=1e-6), row


def test_editing_part_of_a_design(shelves):
    before = shelves.view()["design"]["parts"]
    said = shelves.do("edit_design", {
        "sizes": {"width": 700},
        "change": [{"list": "joins", "which": 1, "set": {"glue": False}}],
    })
    assert "PROBLEM" not in said and "STILL TO DO" not in said
    assert not shelves._built.project.joins[0].connections[0].glued
    after = shelves.view()["design"]["parts"]
    assert after["lower shelf"]["length"] == before["lower shelf"]["length"] + 100
    shelves.do("undo")
    assert shelves.view()["design"]["parts"] == before


@pytest.mark.parametrize("arguments, message", [
    ({}, "Say what to change"),
    ({"change": [{"list": "parts", "which": "lid", "set": {}}]}, "nothing called 'lid'"),
    ({"change": [{"list": "parts", "which": "lower shelf"}]}, "'set' is missing"),
    ({"change": [{"list": "parts", "which": [1], "set": {}}]}, "must be a string or a number"),
    ({"change": {"list": "parts"}}, "must be an array"),
    ({"remove": [{"list": "lids", "which": 1}]}, "must be one of"),
    ({"remove": [{"list": "boards", "which": 1}]}, "no board called"),
])
def test_impossible_edits_change_nothing(shelves, arguments, message):
    before = shelves.view()
    with pytest.raises(ValueError, match=message):
        shelves.do("edit_design", arguments)
    assert shelves.view() == before


def test_the_guide_has_a_design_that_works(workspace):
    plan = json.loads(GUIDE.split("```json")[1].split("```")[0])
    assert workspace.do("save_design", {"plan": plan}).endswith("There are no problems.")
    edit = json.loads(GUIDE.split("For example: ")[1].split("\n")[0].rstrip("."))
    workspace.do("edit_design", edit)
    assert workspace.view()["design"]["sizes"][0] == {"name": "width", "value": 700}


def test_matching_pieces_cut_separately_get_a_tip(workspace):
    """AIs are told to use a loop, and may then change the design without another sketch."""
    plan = json.loads(GUIDE.split("```json")[1].split("```")[0])
    slat = next(cut for cut in plan["cuts"] if cut["piece"] == "slat")
    foot = next(cut for cut in plan["cuts"] if cut["piece"] == "foot")
    slat["times"] = 1
    plan["cuts"].append({**slat, "piece": "other slat"})
    first = next(part for part in plan["parts"] if part["name"] == "slat 1")
    del first["repeat"]
    plan["parts"].append({**first, "name": "slat 2", "piece": "other slat", "position": [0, "depth - slat", "slat"]})
    assert foot["times"] == 2
    said = workspace.do("save_design", {"plan": plan})
    assert "TIP: slat and other slat are the same size but are cut separately" in said
    assert "no problems" not in said and "STILL TO DO" not in said
    assert workspace.view()["advice"] == []  # The person has nothing to fix.
    workspace.do_for_ai("edit_design", {"sizes": {"width": 650}})


# Rough sketches.

STOOL = {"name": "Stool", "about": "Simple", "boxes": [[0, 0, 400, 300, 200, 20]], "lines": [[0, 0, 0, 300, 0, 400]]}


def test_a_sketch_is_drawn_where_the_design_will_stand(shelves):
    design = shelves.view()["design"]
    shelves.do("sketch_idea", {**STOOL, "middle": 500, "back": 1000})
    view = shelves.view()
    (idea,) = view["ideas"]
    assert view["design"]["parts"] == design["parts"]  # It is only a sketch.
    assert idea["boxes"][0][0] == [350, 800, 400] and idea["boxes"][0][7] == [650, 1000, 420]
    assert idea["lines"] == [[[350, 800, 0], [650, 800, 400]]]

    plan = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert '"middle": 500' in shelves.do("choose_idea", {"name": "Stool"})
    shelves.do("save_design", {"plan": plan})
    view = shelves.view()
    assert view["ideas"] == [] and view["picked"] == ""
    assert view["design"]["stand"]["middle"] == 500 and view["design"]["high"][1] == pytest.approx(1000)
    shelves.do("undo")
    assert shelves.view()["picked"] == "Stool"


def test_a_turned_sketch(workspace):
    workspace.do("sketch_idea", {**STOOL, "turn": -90, "middle": 1900})
    corners = torch.tensor(workspace.view()["ideas"][0]["boxes"][0])
    assert (corners.amax(0) - corners.amin(0)).tolist() == pytest.approx([200, 300, 20])
    assert corners[:, 0].max().item() == pytest.approx(2000)


def test_an_ai_can_only_design_from_a_chosen_sketch(shelves):
    edit = {"sizes": {"width": 640}}
    with pytest.raises(ValueError, match="Sketch this first"):
        shelves.do_for_ai("edit_design", edit)
    shelves.do_for_ai("sketch_idea", {**STOOL, "middle": 700})
    with pytest.raises(ValueError, match="Sketch this first"):
        shelves.do_for_ai("edit_design", edit)
    shelves.do("choose_idea", {"name": "Stool"})
    shelves.do_for_ai("edit_design", edit)
    view = shelves.view()
    assert view["design"]["stand"]["middle"] == 700 and view["ideas"] == [] and view["picked"] == ""
    with pytest.raises(ValueError, match="Sketch this first"):
        shelves.do_for_ai("edit_design", edit)
    shelves.do("move_design", {"back": 1500})  # Now there is a problem, which it may fix.
    shelves.do_for_ai("edit_design", {"sizes": {"width": 650}})
    for name in ("change_sizes", "clear_ideas", "jump"):
        with pytest.raises(ValueError, match="no tool called"):
            shelves.do_for_ai(name)


def test_things_stand_inside_an_alcove(shelves):
    # From a real chat, where an AI measured from the wrong corner.
    shelves.do("add_space", {"wall": "back", "from_corner": 270, "width": 1080, "height": 1650, "depth": 210})
    unit = {"name": "Unit", "boxes": [[0, 0, 150, 1070, 184, 20], [0, 0, 1000, 1070, 184, 20]], "inside": "Alcove"}
    shelves.do("sketch_idea", unit)
    corners = torch.tensor(shelves.view()["ideas"][0]["boxes"]).view(-1, 3)
    assert corners.amin(0).tolist() == pytest.approx([655, 1426, 150])
    assert corners.amax(0).tolist() == pytest.approx([1725, 1610, 1020])
    spaces = json.loads(shelves.do("describe").splitlines()[0])["spaces"]
    assert spaces[0]["fills_from"] == [650, 1400, 0] and spaces[0]["to"] == [1730, 1610, 1650]

    shelves.do("move_design", {"inside": "Alcove"})
    view = shelves.view()
    assert not view["problems"] and view["design"]["high"][1] == pytest.approx(1610)
    with pytest.raises(ValueError, match="1100 mm wide, but 'Alcove' is only 1080 mm wide"):
        shelves.do("sketch_idea", {**unit, "boxes": [[0, 0, 0, 1100, 184, 20]]})
    with pytest.raises(ValueError, match="1700 mm high"):
        shelves.do("sketch_idea", {**unit, "boxes": [[0, 0, 0, 100, 184, 1700]]})
    with pytest.raises(ValueError, match="no space called 'Hole'. There are: Alcove"):
        shelves.do("sketch_idea", {**unit, "inside": "Hole"})


def test_things_stand_inside_an_alcove_in_the_right_wall(shelves):
    shelves.do("add_space", {"wall": "right", "from_corner": 200, "up": 100, "width": 800, "height": 900, "depth": 280})
    shelves.do("move_design", {"inside": "Alcove"})
    view = shelves.view()
    assert not view["problems"] and view["design"]["high"][0] == pytest.approx(2280)
    assert (view["design"]["low"][1] + view["design"]["high"][1]) / 2 == pytest.approx(800)


def test_a_design_described_as_a_sketch_is_in_the_same_place(shelves):
    shelves.do("move_design", {"bottom": 300, "middle": 900})
    parts = json.loads(shelves.do("describe").splitlines()[0])["design"]["as_a_sketch"]
    assert "line" in parts["left sloping leg"] and "box" in parts["lower shelf"]
    shelves.do("sketch_idea", {
        "name": "Same", "boxes": [p["box"] for p in parts.values() if "box" in p],
        "lines": [p["line"] for p in parts.values() if "line" in p],
    })
    view = shelves.view()
    shelf = list(p for p in parts if "box" in parts[p]).index("lower shelf")
    drawn = torch.tensor(view["ideas"][0]["boxes"][shelf])
    real = shelves._built.parts["lower shelf"].corners
    assert drawn.amin(0).tolist() == pytest.approx(real.amin(0).tolist(), abs=5)
    assert drawn.amax(0).tolist() == pytest.approx(real.amax(0).tolist(), abs=5)


def test_sets_of_sketches(workspace, tmp_path):
    for name in "ABCD":
        workspace.do("sketch_idea", {**STOOL, "name": name})
    with pytest.raises(ValueError, match="already 4"):
        workspace.do("sketch_idea", STOOL)
    workspace.do("sketch_idea", {**STOOL, "name": "B", "about": "Better"})
    assert [idea["about"] for idea in workspace.view()["ideas"]] == ["Simple", "Better", "Simple", "Simple"]
    assert Workspace(tmp_path).view()["ideas"] == workspace.view()["ideas"]
    workspace.do("set_room", {"width": 2100})
    assert workspace._state["ideas"][0]["stand"]["middle"] == 1100
    workspace.do("sketch_idea", {**STOOL, "fresh": True})
    assert [idea["name"] for idea in workspace.view()["ideas"]] == ["Stool"]
    workspace.do("choose_idea", {"name": "Stool"})
    workspace.do("sketch_idea", {**STOOL, "name": "Late"})  # Another arriving doesn't undo the choice.
    assert workspace.view()["picked"] == "Stool"
    workspace.do("clear_ideas")
    assert workspace.view()["ideas"] == []


@pytest.mark.parametrize("changes, message", [
    ({"boxes": [], "lines": []}, "nothing to sketch"),
    ({"boxes": [[0, 0, 0, 5, 5]]}, "Boxes 1 must have 6 things"),
    ({"boxes": [[0, 0, 0, 5, 5, 0]]}, "more than 0"),
    ({"boxes": [[0, 0, 0, 5, 5, "x"]]}, "must be a number"),
    ({"boxes": "big"}, "must be an array"),
])
def test_impossible_sketches(workspace, changes, message):
    before = workspace.view()
    with pytest.raises(ValueError, match=message):
        workspace.do("sketch_idea", {**STOOL, **changes})
    assert workspace.view() == before


def test_waiting_for_a_choice(workspace, monkeypatch):
    with pytest.raises(ValueError, match="no sketches"):
        workspace.do("wait_for_choice")
    workspace.do("sketch_idea", STOOL)
    with pytest.raises(ValueError, match="no sketch called 'Bed'"):
        workspace.do("choose_idea", {"name": "Bed"})
    threading.Timer(0.2, workspace.do, ("choose_idea", {"name": "Stool"})).start()
    assert "They chose this sketch" in workspace.do("wait_for_choice")
    workspace.do("sketch_idea", {**STOOL, "fresh": True})
    threading.Timer(0.2, workspace.do, ("clear_ideas",)).start()
    assert "put the sketches away" in workspace.do("wait_for_choice")
    monkeypatch.setattr("woodtorch_studio.workspace.workspace.CHOOSING_TIME", 0.1)
    workspace.do("sketch_idea", STOOL)
    assert "haven't chosen yet" in workspace.do("wait_for_choice")


# Loading.


def test_the_page_opens_before_the_slow_packages_load():
    code = "import sys, woodtorch_studio.server; sys.exit('torch' in sys.modules or 'woodtorch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0


@pytest.fixture
def loading():
    server = StudioServer(None, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_requests_wait_until_everything_has_loaded(loading, tmp_path):
    assert json.loads(ask(loading, "GET", "/api/loading")[1]) == {"ready": False, "steps": [], "problem": ""}
    assert ask(loading, "GET", "/")[0] == 200
    threading.Timer(0.3, loading.load, (tmp_path,)).start()
    assert rpc(loading, "initialize")["instructions"] == GUIDE
    state = json.loads(ask(loading, "GET", "/api/loading")[1])
    assert state["ready"] and all(step["done"] for step in state["steps"])


def test_work_that_cannot_be_opened_is_explained(loading, tmp_path):
    (tmp_path / "workspace.json").write_text("{", encoding="utf-8")
    loading.load(tmp_path)
    state = json.loads(ask(loading, "GET", "/api/loading")[1])
    assert not state["ready"] and "Can't read the saved work" in state["problem"]
    status, body = ask(loading, "GET", "/api/view")
    assert status == 503 and "Can't read the saved work" in json.loads(body)["error"]


# Tools.


def test_a_saw_of_your_own_is_used_for_cuts(shelves):
    shelves.do("add_tool", {"kind": "tenon saw", "name": "Grandad's saw", "sizes": {"kerf": 1.2}})
    cut = shelves._built.project.cuts[0]
    assert cut.saw.kerf == 1.2 and cut.saw.label == "Grandad's saw"
    shelves.do("remove_tool", {"name": "Grandad's saw"})
    assert shelves._built.project.cuts[0].saw.kerf == tool_shelf.STARTING_KERF


def test_a_band_saw_stands_in_the_workshop_but_does_not_make_the_cuts(shelves, tmp_path):
    said = shelves.do("add_tool", {"kind": "band saw"})
    assert "Instructions can't use it yet" in said and "MISSING" not in said
    shelves.do("add_tool", {"kind": "band saw", "name": "Big one", "sizes": {"kerf": 1.4, "fence_reach": 450}})
    item = next(item for item in shelves.view()["workshop"]["items"] if item["name"] == "tool:band saw")
    assert item["kept"] == "floor" and item["place"]["on"] == "floor" and shelves.mesh(item["mesh"])
    job = next(job for job in shelves.view()["jobs"] if "band saw" in job["kinds"])
    assert job["not_used_yet"] and job["chosen"] is None
    assert [size["value"] for size in job["tools"][1]["sizes"]] == [1.4, 450, 150]
    with pytest.raises(ValueError, match="can't use a band saw yet"):
        shelves.do("choose_tool", {"name": "band saw"})
    assert {cut.saw.name for cut in shelves._built.project.cuts} == {"tenon saw"}
    # It can't stand in for a missing tenon saw either, and everything is kept.
    shelves.do("remove_tool", {"name": "tenon saw"})
    again = Workspace(tmp_path)
    assert [one["tools"] for one in again.view()["missing"]] == [("tenon saw",)]
    again.do("remove_tool", {"name": "band saw"})
    assert "tool:Big one" in spots(again)


def test_a_different_bench_is_drawn_at_its_real_size(shelves):
    shelves.do("choose_tool", {"name": "sturdy table"})
    shelves.do("add_tool", {"kind": "folding workbench", "name": "Small bench", "sizes": {"top_length": 500, "max_grip": 80}})
    bench = shelves._built.project.toolbox.bench
    assert bench.model_scale[0] == pytest.approx(500 / FoldingWorkbench.top_length)
    assert bench.grips(80) and not bench.grips(81)
    assert "<svg" in shelves.tool_picture("Small bench")


@pytest.mark.parametrize("arguments, message", [
    ({"kind": "tenon saw", "name": "Mine", "sizes": {"kerf": 0}}, "more than 0"),
    ({"kind": "pencil", "name": "Mine", "sizes": {"length": 5}}, "no field"),
    ({"kind": "pencil", "name": "pencil"}, "already a tool"),
    ({"kind": "lathe", "name": "Mine"}, "one of"),
    ({"kind": "pencil", "name": "Mine", "model": "../../secrets"}, "CAD model again"),
])
def test_impossible_tools(workspace, arguments, message):
    with pytest.raises(ValueError, match=message):
        workspace.do("add_tool", arguments)


# The workshop.


def spots(workspace):
    """Where each thing in the workshop is."""
    return {item["name"]: item["place"] for item in workspace.view()["workshop"]["items"] if item["group"] == "kept"}


def take_out(workspace, *names):
    for name in names:
        workspace.do("remove_tool", {"name": name})


QUICK = ["300 mm quick-release clamp", "450 mm quick-release clamp"]
EXTRA = [kind for kind in tool_shelf.KINDS if kind in {"band saw", *QUICK, "drill-driver"} or tool_shelf.JOB_OF[kind] in tool_shelf.EXTRA]  # What people don't start with.


def test_people_start_with_enough_for_any_design(workspace):
    view = workspace.view()
    assert [tool["name"] for job in view["jobs"] for tool in job["tools"]] == [kind for kind in tool_shelf.KINDS if kind not in EXTRA]
    assert view["not_owned"] == EXTRA and view["missing"] == []


def test_every_tool_is_in_one_section(workspace):
    sections = workspace.view()["sections"]
    assert sorted(kind for section in sections for kind in section["kinds"]) == sorted(tool_shelf.KINDS)
    assert next(section["kinds"] for section in sections if section["title"] == "Clamps") == ["F-clamp", *QUICK]


def test_clamps_of_every_kind_are_used(workspace):
    workspace.do("add_tool", {"kind": QUICK[1]})
    assert workspace.view()["not_owned"] == [kind for kind in EXTRA if kind != QUICK[1]]
    workspace.do("add_tool", {"kind": QUICK[0]})
    # The shorter of two alike is easier to handle, so it is used first, in whichever order they are added.
    assert "for when '300 mm quick-release clamp' doesn't fit" in workspace.do("add_tool", {"kind": QUICK[0], "name": "Long one", "sizes": {"opens": 600}})
    workspace.do("load_example")
    toolbox = workspace._built.project.toolbox
    assert [clamp.opens for clamp in toolbox.clamps] == [300, 140, 450, 600]
    assert all(clamp in toolbox.clamps for step in workspace._built.project.joins for clamp in step.clamps)
    workspace.do("choose_tool", {"name": "F-clamp"})
    assert workspace._built.project.toolbox.clamp.name == "F-clamp"
    assert "<svg" in workspace.tool_picture(QUICK[1])


def test_a_clamp_saved_under_its_old_name_is_kept(tmp_path):
    Workspace(tmp_path)
    file = tmp_path / "workshop.json"
    file.write_text(file.read_text(encoding="utf-8").replace('"F-clamp"', '"clamp"'), encoding="utf-8")
    view = Workspace(tmp_path).view()
    (job,) = [job for job in view["jobs"] if job["title"] == "Clamping"]
    assert job["chosen"] == "F-clamp" and [(tool["name"], tool["kind"]) for tool in job["tools"]] == [("F-clamp", "F-clamp")]


def clamps(workspace):
    (job,) = [job for job in workspace.view()["jobs"] if job["title"] == "Clamping"]
    return {tool["name"]: tool["have"] for tool in job["tools"]}


def test_people_say_how_many_clamps_they_have(shelves):
    assert clamps(shelves) == {"F-clamp": 2} and not shelves.view()["missing"]
    shelves.do("set_amount", {"name": "F-clamp", "have": 1})
    (missing,) = shelves.view()["missing"]
    assert "another F-clamp" in missing["text"]
    assert '"have": 1' in shelves.do("describe")
    shelves.do("say_no", {"what": shelves.view()["asks"][-1]["what"]})
    shelves.do("set_amount", {"name": "F-clamp", "have": 2})  # They found another.
    assert not shelves.view()["missing"] and not shelves._state["refused"]
    project = shelves._built.project
    shelves.do("set_amount", {"name": "F-clamp", "have": 6})
    assert shelves._built.project is project  # No step uses more than two, so there's nothing to work out again.
    shelves.do("add_tool", {"kind": QUICK[0], "have": 4})
    assert clamps(shelves) == {"F-clamp": 6, QUICK[0]: 4}


def test_amounts_that_make_no_sense_are_refused(workspace):
    for have, message in ((0, "take it out of the workshop"), (1.5, "whole number")):
        with pytest.raises(ValueError, match=message):
            workspace.do("set_amount", {"name": "F-clamp", "have": have})
    with pytest.raises(ValueError, match="Only clamps, wood and screws are counted"):
        workspace.do("set_amount", {"name": "drill", "have": 2})
    with pytest.raises(ValueError, match="Only clamps are counted"):
        workspace.do("add_tool", {"kind": "drill", "name": "Old drill", "have": 2})
    with pytest.raises(ValueError, match="already something called 'F-clamp'"):
        workspace.do("add_material", {"name": "F-clamp", "length": 900, "width": 90, "thickness": 20})
    workspace.do("add_material", {"name": "Offcut", "length": 900, "width": 90, "thickness": 20})
    with pytest.raises(ValueError, match="wood or screws are called 'Offcut'"):
        workspace.do("add_tool", {"kind": "F-clamp", "name": "Offcut"})


def test_a_workshop_saved_before_clamps_were_counted_has_two(tmp_path):
    Workspace(tmp_path)
    file = tmp_path / "workshop.json"
    saved = json.loads(file.read_text(encoding="utf-8"))
    for tool in saved["tools"]:
        tool.pop("have", None)
    file.write_text(json.dumps(saved), encoding="utf-8")
    assert clamps(Workspace(tmp_path)) == {"F-clamp": 2}


def test_common_screws_can_be_added(workspace):
    common = workspace.view()["common_screws"]
    for screw in common:
        workspace.do("add_screws", screw)
    assert len(workspace.view()["screws"]) == len(common)
    assert "<svg" in workspace.screw_picture(**common[0])


def test_a_design_needs_tools_from_the_workshop(shelves):
    take_out(shelves, "wood glue")
    view = shelves.view()
    not_owned = [kind for kind in tool_shelf.KINDS if kind in (*EXTRA, "wood glue")]
    assert view["not_owned"] == not_owned
    (missing,) = view["missing"]
    assert missing["tools"] == ("wood glue",) and "with screws alone" in missing["text"]
    assert view["design"]["parts"]["lower shelf"]["letter"] == "E"  # It is still a finished design.
    said = shelves.do("describe")
    assert "MISSING TOOL: This needs some wood glue" in said and "There are no problems." not in said
    assert f'"tools_they_do_not_have": {json.dumps(not_owned)}' in said
    with pytest.raises(ValueError, match="missing a tool. This needs some wood glue"):
        shelves.make_booklet()
    assert "There are no problems." in shelves.do("add_tool", {"kind": "wood glue"})
    assert not shelves.view()["missing"]


def test_an_empty_workshop_still_shows_the_design(workspace):
    take_out(workspace, *(kind for kind in tool_shelf.KINDS if kind not in EXTRA))
    workspace.do("load_example")
    view = workspace.view()
    assert view["design"]["parts"] and all(job["chosen"] is None for job in view["jobs"])
    assert ["tenon saw"] in [list(one["tools"]) for one in view["missing"]]
    workspace.do("undo")
    workspace.do("undo")
    assert "wood glue" in view["not_owned"] and "wood glue" not in workspace.view()["not_owned"]


def test_two_benches_of_the_same_kind(shelves):
    shelves.do("add_tool", {"kind": "folding workbench"})
    shelves.do("remove_tool", {"name": "sturdy table"})
    assert {"tool:folding workbench", "tool:folding workbench 2"} <= set(spots(shelves))
    toolbox = shelves._built.project.toolbox
    assert sorted(bench.label for bench in toolbox.benches) == ["", "folding workbench 2"]
    with pytest.raises(ValueError, match="already a tool"):  # Only benches are worth having twice.
        shelves.do("add_tool", {"kind": "pencil"})


def test_another_tool_takes_over_when_one_is_taken_out(shelves):
    take_out(shelves, "folding workbench")
    assert shelves._built.project.toolbox.bench.name == "sturdy table"
    take_out(shelves, "F-clamp")
    (missing,) = shelves.view()["missing"]
    assert missing["tools"] == ("F-clamp", *QUICK)


def test_tools_that_are_not_owned_can_still_be_drawn(workspace):
    take_out(workspace, "pencil")
    assert "<svg" in workspace.tool_picture("pencil")
    with pytest.raises(ValueError, match="no tool called"):
        workspace.tool_picture("lathe")


def test_everything_in_the_workshop_can_be_drawn(server, workspace):
    workspace.do("add_screws", {"length": 40, "diameter": 4, "have": 20})
    shelves_wood(workspace)
    items = [item for item in workspace.view()["workshop"]["items"] if item["group"] == "kept"]
    assert {item["name"].split(":")[0] for item in items} == {"tool", "wood", "screws"}
    for item in items:
        if item["mesh"]:
            status, data = ask(server, "GET", f"/api/mesh?look={quote(item['mesh'])}")
            corners = struct.unpack("11f", data[:44])[:3]
            assert status == 200 and len(data) % 44 == 0
            assert all(abs(corner) <= size + 1 for corner, size in zip(corners, item["size"]))
        else:
            assert item["to_buy"] and len(item["boards"]) == 1
    assert ask(server, "GET", "/api/mesh?look=hammer")[0] == 404
    assert ask(server, "GET", "/api/wood-picture?length=1800&width=40&thickness=20&wood=pine")[1].startswith(b"<svg ")
    assert ask(server, "GET", "/api/screw-picture?length=40&diameter=4")[1].startswith(b"<svg ")
    for bad in ("length=0&diameter=4", "length=x&diameter=4", "length=40"):
        assert ask(server, "GET", f"/api/screw-picture?{bad}")[0] == 404


def test_arranging_the_workshop(shelves, tmp_path):
    before, booklet = spots(shelves), shelves._booklet_key(shelves._state, shelves._built)
    place = {"on": "right", "from_corner": 900, "up": 1200}
    shelves.do("move_in_workshop", {"key": "tool:drill", **place})
    assert spots(shelves) == {**before, "tool:drill": place}  # Nothing else moves.
    shelves.do("move_in_workshop", {"key": "tool:sturdy table", "on": "floor", "x": 1300, "y": 400, "turn": 90})
    assert spots(shelves)["tool:wood glue"] == before["tool:wood glue"]  # It is still on the table.
    assert shelves._booklet_key(shelves._state, shelves._built) == booklet  # The instructions haven't changed.
    assert spots(Workspace(tmp_path)) == spots(shelves)
    shelves.do("undo")
    shelves.do("undo")
    assert spots(shelves) == before


@pytest.mark.parametrize("arguments, message", [
    ({"key": "tool:drill", "on": "floor", "x": 0, "y": 0, "turn": 0}, "can't go there"),
    ({"key": "tool:drill", "on": "back"}, "needs: from_corner, up"),
    ({"key": "tool:hammer", "on": "back", "from_corner": 0, "up": 0}, "isn't in the workshop"),
])
def test_impossible_places(workspace, arguments, message):
    before = spots(workspace)
    with pytest.raises(ValueError, match=message):
        workspace.do("move_in_workshop", arguments)
    assert spots(workspace) == before


def test_small_things_only_stand_on_worktops(workspace):
    workspace.do("move_in_workshop", {"key": "tool:wood glue", "on": "top", "bench": "tool:drill", "x": 0, "y": 0, "turn": 0})
    assert spots(workspace)["tool:wood glue"]["bench"] == "tool:sturdy table"


def test_a_shelf_goes_up_when_there_is_no_bench(workspace):
    take_out(workspace, "folding workbench", "sturdy table")
    assert spots(workspace)["tool:wood glue"]["bench"] == "shelf"
    workspace.do("move_in_workshop", {"key": "shelf", "on": "right", "from_corner": 900, "up": 1100})
    assert spots(workspace)["shelf"]["on"] == "right"


def test_the_workshop_has_a_room_of_its_own(workspace):
    workspace.do("add_shape", {"kind": "box", "width": 400, "height": 900, "x": 100, "y": 100, "in_workshop": True})
    workspace.do("add_space", {"wall": "right", "width": 500, "height": 900, "depth": 150, "in_workshop": True})
    workspace.do("change_thing", {"name": "Box", "new_name": "Cupboard", "in_workshop": True})
    table = spots(workspace)["tool:sturdy table"]
    workspace.do("set_room", {"width": 3600, "in_workshop": True})
    view = workspace.view()
    assert view["shapes"] == view["spaces"] == [] and view["room"]["width"] == 2000
    assert view["workshop"]["room"]["width"] == 3600
    assert view["workshop"]["shapes"][0]["name"] == "Cupboard" and view["workshop"]["shapes"][0]["x"] == 1100
    assert spots(workspace)["tool:sturdy table"]["x"] == table["x"] + 1000  # The same distance from the corner.
    with pytest.raises(ValueError, match="deeper than the wall"):
        workspace.do("change_thing", {"name": "Alcove", "depth": 900, "in_workshop": True})
    workspace.do("remove_thing", {"name": "Alcove", "in_workshop": True})
    assert workspace.view()["workshop"]["spaces"] == []


def test_a_tool_can_not_take_the_name_of_another_kind(workspace):
    take_out(workspace, "F-clamp")
    with pytest.raises(ValueError, match="another kind of tool"):
        workspace.do("add_tool", {"kind": "drill", "name": "F-clamp"})


def test_the_workshop_is_saved_apart_from_the_design(tmp_path):
    first = Workspace(tmp_path / "work", tmp_path / "workshop")
    first.do("load_example")
    take_out(first, "ruler")
    first.do("add_tool", {"kind": "drill", "name": "Old drill", "sizes": {"length": 180}})
    assert "tools" not in json.loads((tmp_path / "work" / "workspace.json").read_text(encoding="utf-8"))
    # Another design uses the same workshop.
    view = Workspace(tmp_path / "other work", tmp_path / "workshop").view()
    assert view["design"] is None and view["not_owned"] == [kind for kind in tool_shelf.KINDS if kind in (*EXTRA, "ruler")]
    assert next(job["chosen"] for job in view["jobs"] if job["title"] == "Drilling") == "Old drill"
    assert Workspace(tmp_path / "work", tmp_path / "workshop").view()["design"]


def test_tools_from_an_older_version_move_to_the_workshop(tmp_path):
    work, workshop, model = tmp_path / "work", tmp_path / "workshop", "0123456789abcdef"
    Workspace(work, work).do("add_tool", {"kind": "drill", "name": "Old drill"})
    tools = json.loads((work / "workshop.json").read_text(encoding="utf-8"))
    tools["tools"][-1]["model"] = model
    state = {**json.loads((work / "workspace.json").read_text(encoding="utf-8")), **tools}
    (work / "workspace.json").write_text(json.dumps(state), encoding="utf-8")
    (work / "models").mkdir()
    (work / "models" / f"{model}.step").write_bytes((MODELS / "drill.step").read_bytes())
    view = Workspace(work, workshop).view()
    assert "Old drill" in [tool["name"] for job in view["jobs"] for tool in job["tools"]]
    assert (workshop / "models" / f"{model}.step").exists() and (workshop / "workshop.json").exists()


@pytest.mark.parametrize("text", ["{", "[]", '{"tools": []}', '{"tools": [], "chosen": {"saw": "tenon saw"}}'])
def test_a_damaged_workshop_is_not_overwritten(tmp_path, text):
    file = tmp_path / "workshop.json"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Can't read the saved work in .*workshop.json"):
        Workspace(tmp_path)
    assert file.read_text(encoding="utf-8") == text


def test_the_workshop_is_saved_in_the_repo(tmp_path):
    repo = Path(__file__).parents[2]
    assert usual_workshop(tmp_path) == repo / "workshop"
    assert "/workshop/" in (repo / ".gitignore").read_text(encoding="utf-8").splitlines()


# Wood and screws.


def shelves_wood(workspace):
    for name, length, width in (("1x2", 2400, 40), ("lower", 1200, 194), ("upper", 1200, 144)):
        workspace.do("add_material", {"name": name, "length": length, "width": width, "thickness": 20})


def test_the_page_asks_about_what_is_not_in_the_workshop(shelves):
    asks = shelves.view()["asks"]
    assert [ask["kind"] for ask in asks] == ["wood"] * 3 + ["screws"] * 2 and not shelves.view()["advice"]
    assert "needs 2 pine boards of 2400 x 40 x 20 mm, which aren't in your workshop" in asks[0]["text"]
    said = shelves.do("describe")
    assert "ASKING THEM: This needs 2 pine boards" in said and "don't add it yourself" in said
    # Saying yes adds what the card describes.
    for ask in asks:
        shelves.do("add_material" if ask["kind"] == "wood" else "add_screws",
                   {k: v for k, v in ask["entry"].items() if ask["kind"] == "wood" or k != "name"})
    view = shelves.view()
    assert view["asks"] == [] and len(view["materials"]) == 3 and len(view["screws"]) == 2
    assert view["uses"][asks[0]["entry"]["name"]] == 2


def test_saying_no_lets_an_ai_change_the_design(shelves):
    change = {"sizes": {"width": 620}}
    with pytest.raises(ValueError, match="Sketch this first"):
        shelves.do_for_ai("edit_design", change)
    ask = shelves.view()["asks"][0]
    shelves.do("say_no", {"what": ask["what"]})
    view = shelves.view()
    assert ask["what"] not in [one["what"] for one in view["asks"]] and "Change the design" in view["advice"][0]
    assert f'"they_can_not_get": ["{ask["what"]}"]' in shelves.do("describe")
    shelves.do_for_ai("edit_design", change)
    with pytest.raises(ValueError, match="doesn't need that any more"):
        shelves.do("say_no", {"what": ask["what"]})
    shelves.do("add_material", ask["entry"])  # They found some after all.
    assert '"they_can_not_get": []' in shelves.do("describe")


def test_the_page_asks_about_tools_too(shelves):
    take_out(shelves, "wood glue")
    ask = shelves.view()["asks"][-1]
    assert ask["kind"] == "tool" and ask["tools"] == ["wood glue"]
    shelves.do("say_no", {"what": ask["what"]})
    assert "tool" not in [one["kind"] for one in shelves.view()["asks"]] and shelves.view()["missing"]
    shelves.do("add_tool", {"kind": "wood glue"})
    take_out(shelves, "wood glue")
    assert shelves.view()["asks"][-1]["kind"] == "tool"  # They had some after all, so ask again.


def test_what_they_have_is_taken_from_the_workshop_first(shelves):
    shelves_wood(shelves)
    shelves.do("add_screws", {"length": 35, "diameter": 4})
    shelves.do("set_amount", {"name": "1x2", "have": 1})
    shelves.do("set_amount", {"name": "4 x 35 mm screws", "have": 5})
    owned = shelves._built.matched.owned
    assert owned.boards == {"batten 1"} and owned.screws[4, 35] == 5
    with pytest.raises(ValueError, match="whole number"):
        shelves.do("set_amount", {"name": "1x2", "have": 1.5})
    with pytest.raises(ValueError, match="no wood or screws called"):
        shelves.do("set_amount", {"name": "2x4", "have": 1})


def test_a_bigger_bundle_of_wood_moves_if_it_has_to(workspace):
    shelves_wood(workspace)
    before = spots(workspace)
    workspace.do("set_amount", {"name": "1x2", "have": 24})
    after = spots(workspace)
    assert after["wood:1x2"] != before["wood:1x2"]
    assert {**after, "wood:1x2": None} == {**before, "wood:1x2": None}


def test_screws_are_known_by_their_size(workspace):
    workspace.do("add_screws", {"length": 40, "diameter": 3.5, "have": 100})
    assert workspace.view()["screws"][0]["name"] == "3.5 x 40 mm screws"
    with pytest.raises(ValueError, match="already some 3.5 x 40 mm"):
        workspace.do("add_screws", {"length": 40, "diameter": 3.5})
    workspace.do("remove_material", {"name": "3.5 x 40 mm screws"})
    assert workspace.view()["screws"] == []


@pytest.mark.parametrize("changes, message", [
    ({"thickness": 50}, "thickness is the smaller"),
    ({"length": 30}, "width is more than the length"),
    ({"wood": "cheese"}, "must be one of"),
    ({"name": " "}, "letters long"),
    ({"length": 0}, "more than 0"),
])
def test_impossible_wood(workspace, changes, message):
    with pytest.raises(ValueError, match=message):
        workspace.do("add_material", {"name": "1x2", "length": 1800, "width": 38, "thickness": 19, **changes})
    assert workspace.view()["materials"] == []


def test_wood_needs_its_own_name(workspace):
    wood = {"name": "1x2", "length": 1800, "width": 38, "thickness": 19}
    workspace.do("add_material", wood)
    with pytest.raises(ValueError, match="already"):
        workspace.do("add_material", wood)


def test_wood_is_given_the_name_people_use():
    batten = {"length": 1800, "width": 38.1, "thickness": 19.05, "wood": "pine"}
    assert supplies.wood_name(batten) == "1x2, 1.8 m"
    assert supplies.wood_name({**batten, "width": 40, "thickness": 20, "wood": "white oak"}) == "white oak 40 x 20, 1.8 m"


def test_common_wood_is_smaller_than_its_name():
    assert supplies.COMMON["1x2"] == {"thickness": 19.05, "width": 38.1}


def test_the_shopping_list_uses_the_names_of_the_wood(shelves):
    shelves_wood(shelves)
    assert shelves._built.matched.names == {
        "batten 1": "1x2", "batten 2": "1x2", "lower shelf board": "lower", "upper shelf board": "upper",
    }


def test_wood_from_an_older_version_moves_to_the_workshop(shelves, tmp_path):
    """It was saved with the design, and nothing had an amount, a place or a room."""
    design, workshop = tmp_path / "workspace.json", tmp_path / "workshop.json"
    old = json.loads(workshop.read_text(encoding="utf-8"))
    tools = {"tools": [{k: v for k, v in tool.items() if k != "place"} for tool in old["tools"]], "chosen": old["chosen"]}
    workshop.write_text(json.dumps(tools), encoding="utf-8")
    state = json.loads(design.read_text(encoding="utf-8"))
    del state["refused"]
    wood = {"name": "1x2", "length": 2400, "width": 40, "thickness": 20, "wood": "pine"}
    design.write_text(json.dumps({**state, "materials": [wood]}), encoding="utf-8")
    again = Workspace(tmp_path)
    assert again.view()["materials"][0] | {"place": None} == {**wood, "have": 0, "place": None}
    again.do("set_amount", {"name": "1x2", "have": 2})
    assert "materials" not in json.loads(design.read_text(encoding="utf-8"))
    assert Workspace(tmp_path).view()["materials"][0]["have"] == 2


def test_adding_a_cad_model(workspace):
    pytest.importorskip("build123d")
    model = workspace.add_model((MODELS / "pencil.step").read_bytes())
    workspace.do("add_tool", {"kind": "pencil", "name": "Red pencil", "model": model})
    assert "<svg" in workspace.tool_picture("Red pencil")
    with pytest.raises(ValueError, match="STEP"):
        workspace.add_model(b"solid cube")


# The page and MCP.


def test_the_page_and_its_files(server):
    for path in ("/", "/studio.js", "/pencil.js", "/ideas.js", "/studio.css", "/comic-mono.woff", "/comic-mono-bold.woff"):
        assert ask(server, "GET", path)[0] == 200, path
    assert ask(server, "GET", "/../workspace.py")[0] == 404
    assert ask(server, "GET", "/instructions")[0] == 404


def test_other_websites_are_refused(server):
    # Without bodies, because closing a connection with one unread can lose the answer.
    assert ask(server, "POST", "/api/do", Origin="http://evil.example")[0] == 403
    assert ask(server, "GET", "/api/view", Host="evil.example")[0] == 403
    assert ask(server, "POST", "/mcp", Origin="null")[0] == 403
    own = f"http://127.0.0.1:{server.port}"
    assert ask(server, "POST", "/api/do", {"name": "load_example"}, Origin=own)[0] == 200


def test_mistakes_come_back_as_messages(server):
    status, body = ask(server, "POST", "/api/do", {"name": "undo"})
    assert (status, json.loads(body)["error"]) == (400, "There is nothing to undo.")
    assert ask(server, "POST", "/api/do", b"{")[0] == 400
    assert ask(server, "POST", "/api/do", b"[]")[0] == 400


def test_the_page_hears_about_changes(server, workspace):
    version = workspace.version
    threading.Timer(0.2, workspace.do, ("load_example",)).start()
    _, body = ask(server, "GET", f"/api/changes?after={version}")
    assert json.loads(body)["version"] > version


def test_mcp(server, workspace):
    hello = rpc(server, "initialize", {"protocolVersion": "2025-06-18"})
    assert hello["protocolVersion"] == "2025-06-18" and "beginner" in hello["instructions"]
    assert ask(server, "POST", "/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
    assert ask(server, "GET", "/mcp")[0] == 405
    names = {tool["name"] for tool in rpc(server, "tools/list")["tools"]}
    assert {"describe", "save_design", "add_space", "add_tool", "sketch_idea", "edit_design"} <= names
    assert not {"load_example", "clear_ideas"} & names
    assert rpc(server, "tools/call", {"name": "read_guide"})["content"][0]["text"] == GUIDE

    example = rpc(server, "tools/call", {"name": "example_design"})["content"][0]["text"]
    refused = rpc(server, "tools/call", {"name": "save_design", "arguments": {"plan": json.loads(example)}})
    assert refused["isError"] and "Sketch this first" in refused["content"][0]["text"]
    rpc(server, "tools/call", {"name": "sketch_idea", "arguments": STOOL})
    workspace.do("choose_idea", {"name": "Stool"})
    saved = rpc(server, "tools/call", {"name": "save_design", "arguments": {"plan": json.loads(example)}})
    assert "There are no problems." in saved["content"][0]["text"] and not saved.get("isError")
    assert "fills_from" in rpc(server, "tools/call", {"name": "describe", "arguments": {}})["content"][0]["text"]
    picture = rpc(server, "tools/call", {"name": "draw_picture", "arguments": {"close_up": True}})["content"][0]
    assert picture["mimeType"] == "image/png"
    assert rpc(server, "tools/call", {"name": "save_design", "arguments": {}})["isError"]


def test_chat(server):
    status, body = ask(server, "POST", "/api/chat", {"message": "Hi", "selected": "Box"})
    lines = [json.loads(line) for line in body.splitlines()]
    assert [line["kind"] for line in lines] == ["doing", "text", "text"]
    assert server.assistant.heard == ["(They have 'Box' selected.)\nHi"]
    assert server.transcript[-1] == {"who": "helper", "text": "Hello there"}
    _, body = ask(server, "POST", "/api/chat", {"message": "break"})
    assert json.loads(body.splitlines()[-1]) == {"kind": "problem", "text": "Out of pencils."}
    ask(server, "POST", "/api/chat/new", {})
    assert not server.transcript and not server.assistant.heard


def test_chat_is_careful_only_when_making_a_design(server):
    ask(server, "POST", "/api/chat", {"message": "Sketch"})
    assert not server.assistant.careful
    ask(server, "POST", "/api/chat", {"message": "Make it", "making": True})
    assert server.assistant.careful


def test_choosing_while_the_helper_is_answering_makes_it_next(server, workspace):
    workspace.do("sketch_idea", STOOL)
    workspace.do("choose_idea", {"name": "Stool"})
    ask(server, "POST", "/api/chat", {"message": "I like that one"})
    assert server.assistant.heard == ["I like that one", "Make “Stool”, the sketch I chose."]
    assert server.assistant.careful


# Pretends to be Claude Code, and says what it was asked and which session it was in.
FAKE = """
import json, sys
heard = sys.stdin.read()
def say(**event): print(json.dumps(event), flush=True)
if "crash" in heard: sys.exit(1)
if "signed out" in heard:
    say(type="result", is_error=True, result="Please run /login")
    sys.exit(1)
say(type="stream_event", event={"type": "content_block_start", "content_block": {"type": "tool_use", "name": "mcp__woodtorch__sketch_idea"}})
print("not json")
for text in ("news " if "The Studio now" in heard else "", sys.argv[-1], " café"):
    say(type="stream_event", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}})
say(type="result", is_error=False, session_id="abc")
"""


@pytest.fixture
def claude(server, tmp_path, monkeypatch):
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    helper, real = ClaudeCode("claude"), ClaudeCode._command
    monkeypatch.setattr(ClaudeCode, "_command", lambda self, url, careful: [
        sys.executable, "-X", "utf8", str(tmp_path / "fake.py"), *real(self, url, careful)[1:],
    ])
    yield lambda message, careful=False: list(helper.reply(message, f"{server.url}/mcp", careful)), helper
    helper.forget()


def test_claude_code_in_the_chat(claude, workspace):
    talk, helper = claude
    first = talk("Hi")
    assert first[0] == Reply("doing", "Sketching an idea")
    assert "".join(reply.text for reply in first[1:]).startswith("news ")
    # The next message carries on, and only hears about the room if it has changed.
    assert "".join(reply.text for reply in talk("Hi")[1:]) == "abc café"
    workspace.do("set_room", {"width": 2500})
    assert "".join(reply.text for reply in talk("Hi")[1:]) == "news abc café"
    helper.forget()
    assert "abc" not in "".join(reply.text for reply in talk("Hi")[1:])


def test_claude_code_is_started_before_it_is_needed(claude, server, monkeypatch):
    talk, helper = claude
    started, real = [], ClaudeCode._start
    monkeypatch.setattr(ClaudeCode, "_start", lambda self, url, careful: started.append(careful) or real(self, url, careful))
    helper.get_ready(f"{server.url}/mcp")
    helper.get_ready(f"{server.url}/mcp")
    assert started == [False]  # One is enough.
    talk("Sketch something")
    helper._settle()
    assert started == [False, True]  # Ready to make the sketch that they choose.
    assert "abc café" in "".join(reply.text for reply in talk("Make it", True))  # The same conversation.
    helper._settle()
    assert started == [False, True, False]
    # A wrong guess is stopped, and the right one is started.
    guess = helper._spare[1]
    talk("Make it", True)
    assert guess.poll() is not None
    helper.forget()
    assert helper._spare is None


def test_claude_code_starts_afresh_after_a_problem(claude):
    talk, helper = claude
    with pytest.raises(RuntimeError, match="isn't signed in"):
        talk("signed out")
    helper._settle()
    assert helper._spare is None  # It would still be signed out after they sign in.


def test_claude_code_going_wrong(claude, monkeypatch):
    talk, helper = claude
    with pytest.raises(RuntimeError, match="isn't signed in"):
        talk("signed out")
    with pytest.raises(RuntimeError, match="stopped before it had finished"):
        talk("crash")
    monkeypatch.setattr(ClaudeCode, "_command", lambda *_: ["no-such-program"])
    with pytest.raises(RuntimeError, match="couldn't be started"):
        talk("Hi")


def test_claude_code_can_only_use_the_studio():
    command = ClaudeCode("claude")._command("http://127.0.0.1:1/mcp", careful=False)
    after = lambda flag: command[command.index(flag) + 1]  # noqa: E731
    assert after("--tools") == "" and after("--allowedTools") == "mcp__woodtorch"
    assert "--strict-mcp-config" in command and after("--permission-mode") == "dontAsk"
    assert after("--model") == claude_code.QUICK[0]
    assert {"mcp__woodtorch__save_design", "mcp__woodtorch__edit_design"} <= set(after("--disallowedTools").split(","))
    command = ClaudeCode("claude")._command("http://127.0.0.1:1/mcp", careful=True)
    assert after("--model") == claude_code.CAREFUL[0]
    assert "save_design" not in after("--disallowedTools") and "sketch_idea" in after("--disallowedTools")


def test_chat_without_an_ai(server):
    server.assistant = None
    assert ask(server, "POST", "/api/chat", {"message": "Hi"})[0] == 400


def test_a_refused_plan_is_kept_as_a_draft(workspace):
    plan = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    good = json.loads(json.dumps(plan["joins"]))
    plan["joins"][2]["at"][0][1] = 9999
    plan["joins"][4]["b"] = "nothing"
    workspace.do("sketch_idea", {"name": "Shelves", "boxes": [[0, 0, 0, 600, 250, 700]]})
    workspace.do("choose_idea", {"name": "Shelves"})
    plan["joins"][0]["a"] = "nobody"
    with pytest.raises(ValueError, match="draft") as refused:
        workspace.do_for_ai("save_design", {"plan": plan})
    assert "Join 1" in str(refused.value) and "Join 5" in str(refused.value)  # Everything at once.
    assert workspace.view()["design"] is None and workspace.picked == "Shelves"  # Nothing has changed.

    def fix(number):
        return {"change": [{"list": "joins", "which": number, "set": good[number - 1]}]}

    # Fixing only some of it keeps that much.
    with pytest.raises(ValueError, match="Join 5"):
        workspace.do_for_ai("edit_design", fix(1))
    with pytest.raises(ValueError, match="number 9"):  # A mistake in the change itself leaves the draft alone.
        workspace.do_for_ai("edit_design", {"change": [{"list": "joins", "which": 9, "set": {}}]})
    workspace.do_for_ai("edit_design", fix(5))
    assert workspace._state["plan"]["joins"][0] == good[0] and workspace._draft is None


def test_a_draft_is_forgotten_when_things_move_on(shelves):
    bad = {"add": [{"list": "joins", "entry": {"a": "lower shelf", "b": "nothing", "glue": True}}]}
    with pytest.raises(ValueError, match="draft"):
        shelves.do("edit_design", bad)
    shelves.do("change_sizes", {"sizes": {"width": 650}})  # The person changes the design themselves.
    shelves.do("edit_design", {"sizes": {"height": 710}})
    plan = shelves._state["plan"]
    assert plan["sizes"]["width"] == 650 and plan["sizes"]["height"] == 710 and len(plan["joins"]) == 5


def test_using_only_what_they_have(shelves):
    plan = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert shelves.view()["asks"]
    shelves.do("use_only_theirs", {"on": True})
    view = shelves.view()
    assert view["only_theirs"] and not view["asks"]  # It says what is wrong, instead of asking to get more.
    assert any("aren't in your workshop" in text and "only what is there" in text for text in view["advice"])
    assert json.loads(shelves.do("describe").splitlines()[0])["only_use_what_they_have"]
    with pytest.raises(ValueError, match="(?s)only the wood and screws that they have.*draft") as refused:
        shelves.do_for_ai("save_design", {"plan": plan})
    assert "2400 x 40 x 20" in str(refused.value)
    for size, have in ((40, 1), (194, 1), (144, 1)):
        shelves.do("add_material", {"name": f"{size}", "length": 2400 if size == 40 else 1200, "width": size, "thickness": 20, "have": have})
    for length in (35, 50):
        shelves.do("add_screws", {"length": length, "diameter": 4, "have": 50})
    with pytest.raises(ValueError, match="needs 2 of “40”, but there is only 1"):  # Listed, but not enough of them.
        shelves.do("save_design", {"plan": plan})
    shelves.do("set_amount", {"name": "40", "have": 2})
    assert "There are no problems" in shelves.do("save_design", {"plan": plan})
    shelves.do("remove_material", {"name": "144"})
    shelves.do("load_example")  # The person can still look at the example.
    shelves.do("use_only_theirs", {"on": False})
    assert shelves.view()["asks"]


def test_standing_on_something(workspace):
    workspace.do("add_shape", {"kind": "cylinder", "name": "Table", "width": 480, "height": 85, "x": 1490, "y": 802, "z": 545})
    workspace.do("add_shape", {"kind": "slope", "name": "Ramp", "width": 300, "height": 300})
    stand = {"name": "Stand", "boxes": [[0, 0, 130, 340, 300, 20], [20, 20, 0, 38, 38, 130]]}
    said = workspace.do("sketch_idea", {**stand, "on": "Table"})
    assert "x 1560 to 1900, y 892 to 1192, z 630 to 780" in said  # In the middle of the table, on its top.
    for wrong, words in (({"on": "Desk"}, "There are: Table"), ({"on": "Ramp"}, "no flat top"), ({"on": "Table", "inside": "x"}, "not both")):
        with pytest.raises(ValueError, match=words):
            workspace.do("sketch_idea", {**stand, **wrong})

    def middle():
        design = workspace.view()["design"]
        return *(pytest.approx((a + b) / 2) for a, b in zip(design["low"][:2], design["high"][:2])), pytest.approx(design["low"][2])

    # The design isn't the size of its sketch, but it still goes in the middle.
    workspace.do("choose_idea", {"name": "Stand"})
    workspace.do("load_example")
    assert middle() == (1730, 1042, 630)
    workspace.do("move_design", {"middle": 700, "back": 900, "bottom": 0})
    workspace.do("move_design", {"on": "Table"})
    assert middle() == (1730, 1042, 630)
    # A table that was removed after sketching doesn't stop the design.
    workspace.do("sketch_idea", {**stand, "on": "Table"})
    workspace.do("choose_idea", {"name": "Stand"})
    workspace.do("remove_thing", {"name": "Table"})
    workspace.do("load_example")


def test_starting_again(shelves):
    shelves.do("add_shape", {"kind": "box", "width": 100, "height": 100, "name": "Cupboard"})
    shelves.do("sketch_idea", {"name": "Taller", "boxes": [[0, 0, 0, 600, 250, 900]]})
    shelves.do("choose_idea", {"name": "Taller"})
    before = shelves.view()
    shelves.do("start_again")
    after = shelves.view()
    assert after["design"] is None and after["ideas"] == [] and after["picked"] == ""
    assert after["shapes"] == before["shapes"] and after["workshop"] == before["workshop"]
    with pytest.raises(ValueError, match="no design to remove"):
        shelves.do("start_again")
    shelves.do("undo")  # One step brings it all back.
    assert shelves.view()["design"] == before["design"] and shelves.picked == "Taller"
    with pytest.raises(ValueError, match="no tool"):  # Only the person can.
        shelves.do_for_ai("start_again")


RACK = next(path for path in EXAMPLE_DESIGNS if path.stem == "shoe_rack").read_text(encoding="utf-8")


def test_a_saved_design_is_opened_in_their_own_workshop(shelves, tmp_path):
    saved = shelves.design_file
    shelves.do("add_tool", {"kind": "tenon saw", "name": "My saw", "sizes": {"kerf": 1.2}})
    shelves.do("choose_tool", {"name": "My saw"})
    shelves.do("sketch_idea", {"name": "Taller", "boxes": [[0, 0, 0, 600, 250, 900]]})
    shelves.do("say_no", {"what": shelves.view()["asks"][0]["what"]})
    shelves.do("move_design", {"back": 700, "bottom": 300, "turn": 90})
    before = shelves.view()
    shelves.do("open_design", {"text": RACK})
    after = shelves.view()
    assert after["design"]["name"] == "Shoe rack" and not after["problems"] and not after["to_do"] and not after["missing"]
    assert after["workshop"] == before["workshop"] and after["room"] == before["room"]
    assert after["ideas"] == [] and len(after["asks"]) == 4  # Two sizes of wood and two of screws.
    assert after["design"]["low"][2] == pytest.approx(0) and after["design"]["high"][1] == pytest.approx(after["room"]["depth"])
    assert shelves._built.project.cuts[0].saw.label == "My saw"
    assert Workspace(tmp_path).view()["design"]["name"] == "Shoe rack"
    shelves.do("undo")  # One step brings everything back.
    assert shelves.view()["design"] == before["design"] and shelves.view()["ideas"] == before["ideas"]
    shelves.do("open_design", {"text": saved})
    assert shelves.view()["design"]["name"] == before["design"]["name"]
    with pytest.raises(ValueError, match="no tool"):  # Only the person can.
        shelves.do_for_ai("open_design", {"text": saved})


def test_a_wide_design_is_opened_clear_of_the_right_wall(workspace):
    plan = json.loads(RACK)
    plan["sizes"]["width"] = 2300  # The room is 2000 wide, but has no left wall.
    plan["boards"][1]["count"] = 6
    workspace.do("open_design", {"text": json.dumps(plan)})
    view = workspace.view()
    assert not view["problems"] and view["design"]["high"][0] == pytest.approx(view["room"]["width"])


def test_a_design_that_can_not_be_opened_changes_nothing(shelves):
    before = shelves.view()
    broken = json.loads(RACK)
    broken["cuts"][0]["board"] = "1x9"
    for text, message in (("hello", "isn't a saved design"), (json.dumps(broken), "no board called '1x9'"), ('{"name": "x", "parts": []}', "no parts")):
        with pytest.raises(ValueError, match=message) as refused:
            shelves.do("open_design", {"text": text})
        assert "can't be opened" in str(refused.value) and "edit_design" not in str(refused.value)
    assert shelves.view() == before


def saved(workspace):
    return {one["name"]: one["key"] for one in workspace.view()["designs"] if one["personal"]}


def test_every_example_design_is_finished(workspace):
    designs = workspace.view()["designs"]
    assert len(designs) == len(EXAMPLE_DESIGNS) and not any(one["personal"] for one in designs)
    for one in designs:
        said = workspace.do("load_design", {"key": one["key"]})
        assert said.startswith(f"Opened {one['name']!r}.") and not {"PROBLEM", "STILL", "MISSING", "ADVICE", "TIP"} & set(said.replace(":", " ").split())
        assert workspace.view()["design"]["name"] == one["name"]


def test_saved_designs_are_kept_apart_from_those_that_are_shipped(workspace, tmp_path):
    shipped = {path: path.read_bytes() for path in EXAMPLE_DESIGNS}
    workspace.do("load_design", {"key": "example/shoe_rack"})
    workspace.do("change_sizes", {"sizes": {"width": 700}})
    workspace.do("keep_design", {"name": "Shoe rack"})  # The same name as an example.
    assert [path.name for path in (tmp_path / "personal_designs").iterdir()] == ["shoe-rack.json"]
    assert workspace.view()["personal_folder"] == str(tmp_path / "personal_designs")
    assert set(EXAMPLE_DESIGNS[0].parent.iterdir()) == set(EXAMPLE_DESIGNS)
    assert all(path.read_bytes() == data for path, data in shipped.items())


def test_designs_are_saved_and_loaded_again(workspace, tmp_path):
    with pytest.raises(ValueError, match="no design to save"):
        workspace.do("keep_design", {"name": "Mine"})
    workspace.do("load_design", {"key": "example/shoe_rack"})
    workspace.do("change_sizes", {"sizes": {"width": 700}})
    workspace.do("keep_design", {"name": "Hall: shoes/boots"})  # Not a name that a file could have.
    assert workspace.view()["design"]["name"] == "Hall: shoes/boots"
    workspace.do("change_sizes", {"sizes": {"width": 500}})
    with pytest.raises(ValueError, match="already have a personal design"):
        workspace.do("keep_design", {"name": "Hall: shoes/boots"})
    workspace.do("keep_design", {"name": "hall shoes boots"})  # A different design, though its file would have the same name.
    workspace.do("start_again")

    again = Workspace(tmp_path)
    assert set(saved(again)) == {"Hall: shoes/boots", "hall shoes boots"}
    for name, width in (("Hall: shoes/boots", 700), ("hall shoes boots", 500)):
        again.do("load_design", {"key": saved(again)[name]})
        assert next(size["value"] for size in again.view()["design"]["sizes"] if size["name"] == "width") == width
    again.do("keep_design", {"name": "Hall: shoes/boots", "replace": True})
    again.do("load_design", {"key": "example/shoe_rack"})  # Examples don't change.
    assert next(size["value"] for size in again.view()["design"]["sizes"] if size["name"] == "width") == 600
    again.do("delete_saved", {"key": saved(again)["hall shoes boots"]})
    assert set(saved(Workspace(tmp_path))) == {"Hall: shoes/boots"} and again.view()["design"]


def test_impossible_saved_designs(shelves, tmp_path):
    before = shelves.view()
    for name, arguments, message in (
        ("load_design", {"key": "personal/../workspace"}, "isn't in the list"), ("delete_saved", {"key": "personal/../workspace"}, "isn't in the list"),
        ("delete_saved", {"key": "example/shoe_rack"}, "can't be deleted"), ("keep_design", {"name": "  "}, "letters long"),
    ):
        with pytest.raises(ValueError, match=message):
            shelves.do(name, arguments)
        with pytest.raises(ValueError, match="no tool"):  # Only the person can.
            shelves.do_for_ai(name, arguments)
    assert shelves.view() == before and (tmp_path / "workspace.json").exists()
    shelves.do("keep_design", {"name": "con"})  # Windows can't have a file with this name.
    (tmp_path / "personal_designs" / "broken.json").write_text("{", encoding="utf-8")
    assert set(saved(Workspace(tmp_path))) == {"con"}


def test_designs_to_load_have_pictures(server):
    status, picture = ask(server, "GET", "/api/design-picture?key=example/shoe_rack")
    assert status == 200 and b"<svg" in picture
    assert ask(server, "GET", "/api/design-picture?key=personal/nothing")[0] == 404


def test_the_page_saves_a_design_as_a_file(server, workspace):
    assert ask(server, "GET", "/api/design")[0] == 404
    assert ask(server, "POST", "/api/do", {"name": "open_design", "arguments": {"text": RACK}})[0] == 200
    status, body = ask(server, "GET", "/api/design")
    assert status == 200 and json.loads(body) == json.loads(RACK)


def test_starting_with_a_saved_design(loading, tmp_path):
    design = tmp_path / "rack.json"
    design.write_text(RACK, encoding="utf-8")
    loading.load(tmp_path / "work", design=design)
    assert loading.workspace.view()["design"]["name"] == "Shoe rack"


def test_starting_with_a_file_that_is_not_a_design(loading, tmp_path):
    design = tmp_path / "notes.json"
    design.write_text("Buy wood", encoding="utf-8")
    loading.load(tmp_path / "work", design=design)
    assert loading.workspace is None and "can't be opened" in loading.problem


def test_an_untidy_plan_is_not_kept(workspace):
    for plan in ({"name": "x", "joins": [{"a": 1}]}, {"name": "x", "parts": ["shelf"]}, {"name": "x", "sizes": 3}):
        with pytest.raises(ValueError) as refused:
            workspace.do("save_design", {"plan": plan})
        assert "draft" not in str(refused.value)
        with pytest.raises(ValueError, match="no design yet"):
            workspace.do("edit_design", {"name": "y"})


def test_making_instructions(shelves, monkeypatch):
    monkeypatch.setattr("woodtorch_studio.workspace.workspace.instructions_html", lambda project, *_: f"<h1>{project.name}")
    shelves.make_booklet()
    deadline = time.time() + 20
    while shelves.view()["booklet"]["state"] != "ready" and time.time() < deadline:
        shelves.wait(shelves.version, 0.2)
    assert shelves.view()["booklet"] == {"state": "ready", "message": "", "current": True}
    assert "Two shelves" in shelves.booklet
    shelves.do("change_sizes", {"sizes": {"width": 700}})
    assert not shelves.view()["booklet"]["current"]


# Designs that are worked out from a few sizes.

STAND = {"name": "Stand", "design": "slatted_stand", "sizes": {"timber_thickness": 19, "timber_width": 38, "across": 300, "slats": 12}}


@pytest.fixture(scope="module")
def stand(tmp_path_factory):
    """A slatted stand in the room, with the tools that people start with."""
    workspace = Workspace(tmp_path_factory.mktemp("stand"))
    workspace.do("open_design", {"text": plan_text(STAND)})
    return workspace


def chosen(workspace):
    """What the page shows for each thing that can be chosen about a design that is made to measure."""
    return {one["name"]: one for one in workspace.view()["design"]["measured"]["choices"]}


def test_a_lap_is_drawn_as_solids_inside_the_whole_board():
    board, _ = TenonSaw(0.5).cut(Board(300, 38, 19, "pine"), Cut("top", "start", 38, depth=9, waste="start"))
    board, _ = TenonSaw(0.5).cut(board, Cut("start", "bottom", 10, depth=38))
    part = PlacedBoard(board, (100, 0, 0))
    solids = scene.part_solids(part)["solids"]
    assert len(solids) > 1 and all(len(solid) == 8 for solid in solids) and "solids" not in scene.part_solids(PlacedBoard(Board(300, 38, 19, "pine")))
    low, high = part.corners.amin(0).tolist(), part.corners.amax(0).tolist()
    assert all(low[axis] - 0.01 <= corner[axis] <= high[axis] + 0.01 for solid in solids for corner in solid for axis in range(3))


def test_what_a_design_needs_is_asked_for(stand):
    view = stand.view()
    assert not view["problems"] and not view["to_do"] and len(view["design"]["parts"]) == 14
    assert {tool for one in view["missing"] for tool in one["tools"]} == {"drill bits"}
    with pytest.raises(ValueError, match="drill bits.*Drill the slats"):
        stand.make_booklet()


def test_its_sizes_can_be_changed_and_bad_ones_change_nothing(stand):
    for sizes, why in (({"across": 9000}, "only be 194 to 600 mm"), ({"timber_width": 500}, "30 to 100 mm wide"), ({"colour": 3}, "no size called 'colour'")):
        with pytest.raises(ValueError, match=why):
            stand.do("change_sizes", {"sizes": sizes})
    assert {one["name"]: one["value"] for one in stand.view()["design"]["sizes"]} == STAND["sizes"]
    stand.do("change_sizes", {"sizes": {"slats": 10}})
    assert len(stand.view()["design"]["parts"]) == 12
    stand.do("undo")
    assert len(stand.view()["design"]["parts"]) == 14


def test_changing_one_side_keeps_the_rest_of_it_still(stand):
    """As when a side is pulled: the side across from it stays where it is."""
    before = stand.view()["design"]
    stand.do("change_sizes", {"sizes": {"length": 1000}, "middle": before["stand"]["middle"] - 200})
    after = stand.view()["design"]
    assert after["high"] == pytest.approx(before["high"]) and after["low"] == pytest.approx([before["low"][0] - 400, *before["low"][1:]])
    assert chosen(stand)["slats"]["value"] == 20 and not chosen(stand)["slats"]["given"]  # The 12 that it had wouldn't fit.
    stand.do("change_sizes", {"sizes": {"slats": 18}})
    assert chosen(stand)["slats"]["given"] and {"value": 18, "text": "18, 19 mm apart"} in chosen(stand)["slats"]["options"]
    stand.do("change_sizes", {"sizes": {"slats": None}})
    assert chosen(stand)["slats"]["value"] == 20
    for _ in range(3):
        stand.do("undo")
    assert stand.view()["design"] == before


def test_ais_are_told_what_they_can_change(stand):
    design = json.loads(stand.describe().split("\n")[0])["design"]
    assert design["can_change"] == {
        "length": "Length, left to right: 200 to 2390 mm", "across": "Width, front to back: 194 to 600 mm",
        "slats": "Slats: 10, 11, 12, 13, 14, or null to have it worked out",
        "timber_thickness": "Timber, its thickness: 19 mm now", "timber_width": "Timber, its width: 38 mm now", "timber_length": "Timber, its length: 2400 mm now",
    }
    stand.do("edit_design", {"sizes": {"length": 1500}})
    assert chosen(stand)["length"]["value"] == 1500 and chosen(stand)["across"]["value"] == 300
    assert "bend" in stand.view()["design"]["measured"]["notes"][0] and not stand.view()["problems"]
    stand.do("undo")
    assert stand.view()["design"]["measured"]["notes"] == ()


def test_a_design_can_be_made_to_measure(workspace):
    [one] = workspace.view()["made_to_measure"]
    assert one["name"] == "Slatted stand" and one["about"] and one["key"] not in {design["key"] for design in workspace.view()["designs"]}
    assert "<svg" in workspace.design_picture(one["key"])
    workspace.do("load_design", {"key": one["key"]})
    view = workspace.view()
    assert not view["problems"] and [(size["text"], size["value"], size["axis"]) for size in chosen(workspace).values() if size["kind"] == "size"] == [("Length", 600, "x"), ("Width", 300, "y")]
    timber = chosen(workspace)["timber_length"]
    assert (timber["thickness"], timber["width"], timber["length"], timber["options"]) == (19, 38, 2400, [])
    workspace.do("keep_design", {"name": "Mine"})
    workspace.do("load_design", {"key": saved(workspace)["Mine"]})
    assert workspace.view()["design"]["measured"] == view["design"]["measured"]
    workspace.do("load_design", {"key": "example/shoe_rack"})
    assert workspace.view()["design"]["measured"] is None and "can_change" not in json.loads(workspace.describe().split("\n")[0])["design"]


def test_it_is_made_from_their_own_wood(workspace):
    for name, length, width, thickness, have in (("Shelf board", 1800, 184, 19, 3), ("1x2, to buy", 2400, 38.1, 19.05, 0), ("1x2, short", 1800, 38.1, 19.05, 4), ("Oak", 1800, 38, 19, 5)):
        workspace.do("add_material", {"name": name, "length": length, "width": width, "thickness": thickness, "have": have, "wood": "white oak" if name == "Oak" else "pine"})
    workspace.do("load_design", {"key": "measure/slatted_stand"})
    timber = chosen(workspace)["timber_length"]
    assert (timber["length"], [one["name"] for one in timber["options"]]) == (1800, ["1x2, short", "1x2, to buy"]) and "1x2, short" in workspace.view()["uses"]
    workspace.do("change_sizes", {"sizes": timber["options"][1]["sizes"]})
    assert chosen(workspace)["timber_length"]["length"] == 2400 and chosen(workspace)["length"]["value"] == 600


def test_saved_work_opens_after_its_design_has_changed(tmp_path):
    """A new version of a design mustn't stop the Studio, or hide what they had."""
    Workspace(tmp_path).do("open_design", {"text": plan_text(STAND)})
    file = tmp_path / "workspace.json"
    saved_work = json.loads(file.read_text(encoding="utf-8"))
    saved_work["plan"]["sizes"] = {"length": 600, "across": 320, "slats": 40, "feet": 4}
    file.write_text(json.dumps(saved_work), encoding="utf-8")
    opened = Workspace(tmp_path)
    assert (chosen(opened)["length"]["value"], chosen(opened)["across"]["value"], chosen(opened)["slats"]["value"]) == (600, 320, 12)
