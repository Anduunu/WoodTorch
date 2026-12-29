import json
import threading
import time
from http.client import HTTPConnection

import pytest
import torch

from woodtorch import build_project
from woodtorch.instructions import instructions_html
from woodtorch_studio import EXAMPLE, tool_shelf, wood_shelf
from woodtorch_studio.assistant import Assistant, Reply
from woodtorch_studio.mcp import GUIDE
from woodtorch_studio.server import StudioServer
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

    def reply(self, message, mcp_url):
        self.heard.append(message)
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


# Tools.


def test_a_saw_of_your_own_is_used_for_cuts(shelves):
    shelves.do("add_tool", {"kind": "tenon saw", "name": "Grandad's saw", "sizes": {"kerf": 1.2}})
    cut = shelves._built.project.cuts[0]
    assert cut.saw.kerf == 1.2 and cut.saw.label == "Grandad's saw"
    shelves.do("remove_tool", {"name": "Grandad's saw"})
    assert shelves._built.project.cuts[0].saw.kerf == tool_shelf.STARTING_KERF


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
    ({"kind": "chisel", "name": "Mine"}, "one of"),
    ({"kind": "pencil", "name": "Mine", "model": "../../secrets"}, "CAD model again"),
])
def test_impossible_tools(workspace, arguments, message):
    with pytest.raises(ValueError, match=message):
        workspace.do("add_tool", arguments)


def test_standard_tools_stay(workspace):
    with pytest.raises(ValueError, match="standard"):
        workspace.do("remove_tool", {"name": "pencil"})


# Wood.


def shelves_wood(workspace):
    for name, length, width in (("1x2", 2400, 40), ("lower", 1200, 194), ("upper", 1200, 144)):
        workspace.do("add_material", {"name": name, "length": length, "width": width, "thickness": 20})


def test_any_wood_will_do_until_some_is_listed(shelves):
    assert not any("board" in advice for advice in shelves.view()["advice"])


def test_a_design_is_checked_against_the_wood_list(shelves):
    shelves.do("add_material", {"name": "1x2, 1.8 m", "length": 1800, "width": 38.1, "thickness": 19.05})
    said = shelves.do("describe")
    assert "This needs 2 pine boards of 2400 x 40 x 20 mm, which aren't on your wood list" in said
    assert "1x2, 1.8 m" in said
    assert not shelves.view()["to_do"]  # They may still buy other wood.

    shelves.do("remove_material", {"name": "1x2, 1.8 m"})
    shelves_wood(shelves)
    assert not any("wood list" in advice for advice in shelves.view()["advice"])
    assert shelves._built.shop_names["batten 1"] == "1x2"
    shelves.do("add_material", {"name": "oak", "length": 1800, "width": 40, "thickness": 20, "wood": "white oak"})
    shelves.do("remove_material", {"name": "1x2"})
    assert any("2400 x 40 x 20" in advice for advice in shelves.view()["advice"])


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


def test_wood_needs_its_own_name_and_can_be_drawn(workspace):
    wood = {"name": "1x2", "length": 1800, "width": 38, "thickness": 19}
    workspace.do("add_material", wood)
    with pytest.raises(ValueError, match="already"):
        workspace.do("add_material", wood)
    assert workspace.wood_picture("1x2").startswith("<svg ")
    with pytest.raises(ValueError, match="no wood called"):
        workspace.wood_picture("2x4")


def test_common_wood_is_smaller_than_its_name():
    assert wood_shelf.COMMON["1x2"] == {"thickness": 19.05, "width": 38.1}


def test_the_shopping_list_uses_the_names_of_the_wood(shelves):
    shelves_wood(shelves)
    page = instructions_html(shelves._built.project, shelves._built.shop_names)
    assert "2&times; pine board</b><p><i>1x2</i></p>" in page


def test_work_saved_before_there_was_a_wood_list_still_opens(shelves, tmp_path):
    file = tmp_path / "workspace.json"
    state = json.loads(file.read_text(encoding="utf-8"))
    del state["materials"]
    file.write_text(json.dumps(state), encoding="utf-8")
    assert Workspace(tmp_path).view()["materials"] == []


def test_adding_a_cad_model(workspace):
    pytest.importorskip("build123d")
    model = workspace.add_model((MODELS / "pencil.step").read_bytes())
    workspace.do("add_tool", {"kind": "pencil", "name": "Red pencil", "model": model})
    assert "<svg" in workspace.tool_picture("Red pencil")
    with pytest.raises(ValueError, match="STEP"):
        workspace.add_model(b"solid cube")


# The page and MCP.


def test_the_page_and_its_files(server):
    for path in ("/", "/studio.js", "/pencil.js", "/studio.css", "/caveat.woff"):
        assert ask(server, "GET", path)[0] == 200, path
    assert ask(server, "GET", "/../workspace.py")[0] == 404
    assert ask(server, "GET", "/instructions")[0] == 404


def test_other_websites_are_refused(server):
    body = {"name": "undo"}
    assert ask(server, "POST", "/api/do", body, Origin="http://evil.example")[0] == 403
    assert ask(server, "GET", "/api/view", Host="evil.example")[0] == 403
    assert ask(server, "POST", "/mcp", body, Origin="null")[0] == 403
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
    assert {"describe", "save_design", "add_space", "add_tool"} <= names and "load_example" not in names

    example = rpc(server, "tools/call", {"name": "example_design"})["content"][0]["text"]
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


def test_chat_without_an_ai(server):
    server.assistant = None
    assert ask(server, "POST", "/api/chat", {"message": "Hi"})[0] == 400


def test_making_instructions(shelves, monkeypatch):
    monkeypatch.setattr("woodtorch_studio.workspace.instructions_html", lambda project, names: f"<h1>{project.name}")
    shelves.make_booklet()
    deadline = time.time() + 20
    while shelves.view()["booklet"]["state"] != "ready" and time.time() < deadline:
        shelves.wait(shelves.version, 0.2)
    assert shelves.view()["booklet"] == {"state": "ready", "message": "", "current": True}
    assert "Two shelves" in shelves.booklet
    shelves.do("change_sizes", {"sizes": {"width": 700}})
    assert not shelves.view()["booklet"]["current"]
