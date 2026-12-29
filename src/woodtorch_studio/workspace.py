"""One person's room, design and workshop, and everything that can be done to them.

All changes go through ``Workspace.do``, whether they come from the page or from an AI.
Nothing here is shared between workspaces, so a web app could give one to each person.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from woodtorch import render, workshop
from woodtorch.cad import write_triangles
from woodtorch.clamping import MOST_AT_ONCE
from woodtorch.connections import Suitability
from woodtorch.guides import Workshop, piece_item, shortened, tool_item
from woodtorch.instructions import instructions_html
from woodtorch.mesh import Mesh, vector
from woodtorch.needs import Missing, missing_tools, screws_needed
from woodtorch.placement import PlacedBoard
from woodtorch.plan import PLAN_LISTS, build_project, can_edit, edit_plan, plan_sizes
from woodtorch.project import Project
from woodtorch.render import WHITE, Item, Scene
from woodtorch.tools import TenonSaw
from woodtorch.wood import SPECIES
from woodtorch.world import Box, Cylinder, Room, Slope, Solid, Space, board_solid, clashes, overlap, stand
from woodtorch_studio import EXAMPLE, scene, supplies, tool_shelf
from woodtorch_studio.mcp import GUIDE

LARGEST = 20000.0  # Bigger than any room corner needs to be.
MOST_THINGS = 60
CLASH_TOLERANCE = 0.05
PICTURE = 270, 180  # The width and height of a picture on a card.
_UNDO_STEPS = 100
MOST_IDEAS = 4  # More are hard to choose between.
CHOOSING_TIME = 45.0  # Many AI apps give up on a tool after 60 seconds.
_STYLE = Path(render.__file__).read_bytes()
_ROOM_FIELDS = ("width", "depth", "height", "wall")
_WORKSHOP_FIELDS = ("tools", "chosen", "materials", "screws", "shop")  # Saved in a file of their own.
_PLACES = {"back": ("from_corner", "up"), "right": ("from_corner", "up"), "floor": ("x", "y", "turn"), "top": ("bench", "x", "y", "turn")}
MOST_OWNED = 9999
_SHAPE_FIELDS = ("width", "depth", "height", "x", "y", "z", "turn", "upside_down")
_SPACE_FIELDS = ("wall", "from_corner", "up", "width", "height", "depth")

_SIZE = {"type": "number", "exclusiveMinimum": 0, "maximum": LARGEST}
_PLACE = {"type": "number", "minimum": -LARGEST, "maximum": LARGEST}
_NAME = {"type": "string", "minLength": 1, "maxLength": 40}
_HAVE = {"type": "number", "minimum": 0, "maximum": MOST_OWNED}
_SIX = {"type": "array", "items": _PLACE, "minItems": 6, "maxItems": 6}
_LIST = {"type": "string", "enum": list(PLAN_LISTS)}
_WHICH = {
    "type": ["string", "number"],
    "description": "A board's or part's name, the piece a cut makes, \"a to b\" for a join, or its number in the list, from 1",
}


def _note(schema: dict, description: str) -> dict:
    return {**schema, "description": description}


_WALL = {"type": "string", "enum": ["back", "right"]}
_IN_WORKSHOP = {"in_workshop": _note(
    {"type": "boolean"}, "True for the room that their workshop is in. Leave out for the room that the design is for."
)}
_THING = {
    "width": _note(_SIZE, "Left to right. For a cylinder, its diameter."),
    "depth": _note(_SIZE, "Front to back. For a space, how far it goes into the wall."),
    "height": _SIZE,
    "x": _note(_PLACE, "Left side"),
    "y": _note(_PLACE, "Front"),
    "z": _note(_PLACE, "Bottom. 0 is the floor."),
    "turn": _note(_PLACE, "Degrees anticlockwise from above, about its own middle"),
    "upside_down": _note({"type": "boolean"}, "Slopes only: a sloping ceiling instead of a ramp"),
    "wall": _note(_WALL, "Spaces only: which wall it is in"),
    "from_corner": _note({**_PLACE, "minimum": 0}, "Spaces only: from the corner where the two walls meet, which is on the right of the back wall, to its nearest side"),
    "up": _note({**_PLACE, "minimum": 0}, "Spaces only: height of its bottom above the floor"),
}


@dataclass(frozen=True)
class Action:
    run: Callable
    description: str
    schema: dict
    read_only: bool
    for_ai: bool
    from_sketch: bool  # AIs may only use it to make a sketch that the person has chosen.


_INSIDE = _note(_NAME, "The name of a space, such as an alcove, to stand it in. This works out the rest, so give nothing else")
_ON = _note(_NAME, "The name of a shape in the room, such as a table, to stand it on, in the middle of its top. This works out the rest, so give nothing else")
_STAND = {
    "middle": _note(_PLACE, "x of its middle, from left to right"),
    "back": _note(_PLACE, "y of its furthest back point. A bigger y is further back, so this is the middle plus half the depth"),
    "bottom": _note(_PLACE, "z of its lowest point"),
    "turn": _note(_PLACE, "Degrees anticlockwise from above. -90 puts its back against the right wall."),
}


def _each(description: str, properties: dict, required: tuple[str, ...]) -> dict:
    one = {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}
    return {"type": "array", "items": one, "description": description}


def _action(description: str, properties: dict | None = None, required=(), *, read_only=False, for_ai=True,
            from_sketch=False):
    schema = {
        "type": "object", "properties": properties or {}, "required": list(required),
        "additionalProperties": False,
    }

    def mark(method):
        method.action = Action(method, description, schema, read_only, for_ai, from_sketch)
        return method

    return mark


def check(value: object, schema: Mapping, where: str = "") -> None:
    """Raise ``ValueError`` unless a value fits a schema. Covers what the actions use."""
    kinds = {"object": Mapping, "array": list, "string": str, "number": (int, float), "boolean": bool}
    kind, name = schema.get("type"), where or "This"
    if isinstance(kind, list):  # Any one of these will do.
        if not any(isinstance(value, kinds[one]) for one in kind) or isinstance(value, bool):
            raise ValueError(f"{name} must be a {' or a '.join(kind)}")
        kind = "number" if isinstance(value, (int, float)) else None
    if kind and (not isinstance(value, kinds[kind]) or (kind == "number" and isinstance(value, bool))):
        raise ValueError(f"{name} must be {'an' if kind in ('object', 'array') else 'a'} {kind}")
    if kind == "object":
        known = schema.get("properties", {})
        for key in schema.get("required", ()):
            if key not in value:
                raise ValueError(f"{key!r} is missing")
        for key, one in value.items():
            if key in known:
                check(one, known[key], key.replace("_", " ").capitalize())
            elif not schema.get("additionalProperties", True):
                raise ValueError(f"There is no field called {key!r}. Use: {', '.join(known)}")
    if kind == "array":
        least, most = schema.get("minItems", 0), schema.get("maxItems", math.inf)
        if not least <= len(value) <= most:
            raise ValueError(f"{name} must have {least if least == most else f'{least} to {most}'} things in it, not {len(value)}")
        for index, one in enumerate(value, 1):
            check(one, schema["items"], f"{name} {index}")
    if kind == "number":
        if not math.isfinite(value):
            raise ValueError(f"{name} must be an ordinary number")
        if value <= schema.get("exclusiveMinimum", -math.inf):
            raise ValueError(f"{name} must be more than {schema['exclusiveMinimum']}")
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError(f"{name} must be from {schema.get('minimum', 0):g} to {schema['maximum']:g}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{name} must be one of: {', '.join(schema['enum'])}")
    if kind == "string" and not schema.get("minLength", 0) <= len(value.strip()) <= schema.get("maxLength", 10**6):
        raise ValueError(f"{name} must be 1 to {schema.get('maxLength')} letters long")


def _save(path: Path, data: str | bytes) -> None:
    """Write beside the file first, so that a crash can't leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_suffix(f".{threading.get_ident()}.new")
    beside.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    os.replace(beside, path)


def _new_state() -> dict:
    return {
        "room": {"width": 2000.0, "depth": 1400.0, "height": 2200.0, "wall": 300.0},
        "shapes": [], "spaces": [], "plan": None,
        "stand": {"middle": 1000.0, "back": 1400.0, "bottom": 0.0, "turn": 0.0},
        **tool_shelf.new_workshop(), "materials": [], "screws": [],
        # The room that the workshop is in. Things in it keep their own places.
        "shop": {"room": {"width": 2600.0, "depth": 1800.0, "height": 2500.0, "wall": 200.0}, "shapes": [], "spaces": [], "shelf": None},
        "ideas": [], "picked": "",  # Rough sketches, and the name of the one to make.
        "refused": [],  # What they said they can't get for this design.
        "only_theirs": False,  # Whether designs may only use wood and screws that they already have.
    }


@lru_cache(maxsize=256)
def _tool_look(facts: str, models: Path) -> tuple[Mesh, workshop.Thing]:
    tool = tool_shelf.make_tool({"name": "", **json.loads(facts)}, models)
    return workshop.tool_at_rest(tool), workshop.tool_thing(tool)


@dataclass(frozen=True, eq=False)
class _Kept:
    """Something kept in the workshop, and what it looks like. Wood has ``boards`` instead of a mesh."""

    entry: dict
    thing: workshop.Thing
    mesh: Callable[[], Mesh] | None = None
    look: str = ""  # Changes when its mesh would.
    boards: tuple[torch.Tensor, ...] = ()
    to_buy: bool = False


@dataclass(frozen=True, eq=False)
class _Built:
    """Everything worked out from a state."""

    room: Room
    shapes: dict[str, Solid]
    project: Project | None
    parts: dict[str, PlacedBoard]
    problems: list[dict]  # Things in the same place, which must be fixed.
    to_do: str  # What is missing before instructions can be made.
    missing: list[Missing]  # Tools it needs that aren't in the workshop.
    advice: list[str]
    tips: list[str]  # Ways to make it simpler, for whoever is designing it.
    matched: supplies.Matched  # Its wood and screws, compared with what is in the workshop.
    asks: list[dict]  # What to ask the person about adding to the workshop.


def _bounds(parts: Mapping[str, PlacedBoard]) -> tuple[list[float], list[float]]:
    corners = torch.cat([part.corners for part in parts.values()])
    return corners.amin(0).tolist(), corners.amax(0).tolist()


def _shape_solid(entry: Mapping) -> Solid:
    size = entry["width"], entry["depth"], entry["height"]
    place = (entry["x"], entry["y"], entry["z"]), entry["turn"]
    if entry["kind"] == "cylinder":
        return Cylinder(size[0], size[2], *place).solid
    if entry["kind"] == "slope":
        return Slope(*size, *place, upside_down=entry["upside_down"]).solid
    return Box(*size, *place).solid


def _mm(value: float) -> str:
    return f"{value:.0f} mm" if value >= 1 else "less than 1 mm"


def _way_out(room: Room, parts: Mapping[str, PlacedBoard], names: list[str], other: str) -> str:
    """How to stop some parts from going into something in the room."""
    if other not in room.solids:
        return f"The wood goes into “{other}”. Move one of them out of the way."
    low, high = _bounds({name: parts[name] for name in names})
    if other == "floor":
        return f"The wood goes into the floor. Move it up by {_mm(-low[2])}."
    if other == "ceiling":
        far = _mm(high[2] - room.height.item())
        return f"The wood goes into the ceiling. Move it down by {far}, or make it shorter."
    axis, way = (1, "forward") if other == "back wall" else (0, "left")
    wall = room.solids[other]
    far = 0.0
    for name in names:
        board = board_solid(parts[name])
        hit = overlap(Solid(board.corners.unsqueeze(-3), board.faces, board.edges), wall) > CLASH_TOLERANCE
        front = wall.corners[..., axis].amin(-1)[hit]
        far = max(far, (board.corners[..., axis].max() - front.min()).item())
    return f"The wood goes into the {other}. Move it {way} by {_mm(far)}, or carve a space in the wall for it."


class Workspace:
    actions: dict[str, Action] = {}

    def __init__(self, folder: str | Path, workshop: str | Path | None = None) -> None:
        """Open the work saved in ``folder``. Their tools, wood and screws are saved in
        ``workshop``, which is the same folder by default."""
        self.folder = Path(folder)
        self.workshop = Path(workshop) if workshop is not None else self.folder
        self.models = self.workshop / "models"
        self._file = self.folder / "workspace.json"
        self._workshop_file = self.workshop / "workshop.json"
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._model_lock = threading.Lock()
        self._picture_lock = threading.Lock()  # Two requests for one picture mustn't both write its file.
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._project: tuple[str, Project | None] = ("", None)
        self._draft: tuple[dict, tuple] | None = None  # A plan that was refused, and what it was to replace.
        self._booklet = {"state": "none", "key": "", "html": "", "message": ""}
        self.version = 1
        self._state = _new_state()
        # Work saved by an older version may lack newer fields.
        with self._reading(self._file):
            if self._file.exists():
                self._state.update(json.loads(self._file.read_text(encoding="utf-8")))
                tool_shelf.bring_up_to_date(self._state)
        with self._reading(self._workshop_file):
            if self._workshop_file.exists():
                saved = json.loads(self._workshop_file.read_text(encoding="utf-8"))
                tool_shelf.bring_up_to_date(saved)
                older = self._state["materials"]  # Wood used to be saved with the design.
                self._state.update({field: saved[field] for field in ("tools", "chosen")})
                self._state.update({field: saved.get(field, _new_state()[field]) for field in _WORKSHOP_FIELDS[2:]})
                names = {entry["name"] for entry in self._state["materials"]}
                self._state["materials"] += [entry for entry in older if entry["name"] not in names]
                self._check_workshop(self._state)
                self._settle(self._state)
            else:
                self._start_workshop()
        with self._reading(self._file):
            self._built = self._build(self._state)

    @staticmethod
    @contextmanager
    def _reading(file: Path) -> Iterator[None]:
        """Say which file is damaged, without changing it."""
        try:
            yield
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                f"Can't read the saved work in {file}: {error}. Move that file "
                "somewhere else to start again, or fix it"
            ) from error

    def _check_workshop(self, state: dict) -> None:
        for entry in state["materials"]:
            entry.setdefault("have", 0)
            supplies.make_board(entry)
        for entry in state["tools"]:
            tool_shelf.make_tool(entry, self.models)
        for job, name in state["chosen"].items():
            if tool_shelf.JOB_OF[self._tool_entry(state, name)["kind"]] != job:
                raise ValueError(f"{name!r} is the wrong tool for its job")

    def _start_workshop(self) -> None:
        """Save a first workshop. Older versions kept the tools with the rest of the work."""
        for entry in self._state["tools"]:
            for old in (self.folder / "models").glob(f"{entry['model']}.*") if entry["model"] else ():
                if not (self.models / old.name).exists():
                    self.models.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old, self.models)
        self._check_workshop(self._state)
        self._settle(self._state)
        self._save_workshop(self._state)

    def _save_workshop(self, state: dict) -> None:
        _save(self._workshop_file, json.dumps({field: state[field] for field in _WORKSHOP_FIELDS}, indent=1))

    # Working things out.

    @staticmethod
    def _room(area: Mapping) -> tuple[Room, dict[str, Solid]]:
        """A room and what is in its way, for the design or for the workshop."""
        room = Room(**area["room"], spaces=[
            Space(**{field: s[field] for field in _SPACE_FIELDS}) for s in area["spaces"]
        ])
        return room, {entry["name"]: _shape_solid(entry) for entry in area["shapes"]}

    def _build(self, state: dict) -> _Built:
        room, shapes = self._room(state)
        project = self._make_project(state)
        if project is None:
            return _Built(room, shapes, None, {}, [], "There is no design yet.", [], [], [], supplies.Matched(), [])
        parts = stand(project.parts, **state["stand"])
        problems = [
            {
                "text": f"“{clash.part}” and “{clash.other}” pass through each other by {_mm(clash.depth.item())}. "
                "Two pieces of wood can't be in the same place, so the design needs to change.",
                "parts": [clash.part, clash.other], "with": "",
            }
            for clash in clashes(parts, tolerance=CLASH_TOLERANCE, among_parts=True)
        ]
        # One message for each thing the wood goes into, however many pieces do.
        hits: dict[str, list[str]] = {}
        for clash in clashes(parts, {**room.solids, **shapes}, CLASH_TOLERANCE, among_parts=False):
            hits.setdefault(clash.other, []).append(clash.part)
        problems += [
            {"text": _way_out(room, parts, names, other), "parts": names, "with": other}
            for other, names in hits.items()
        ]
        to_do = ""
        if not project.joins:
            to_do = "The pieces haven't been joined together yet."
        else:
            try:
                project.check()
            except ValueError as error:
                to_do = f"{error}."
        # Say each piece of advice once, however many joints it is about.
        about: dict[str, list[str]] = {}
        for step in project.joins:
            for c in step.connections:
                if c.advice.worst is not Suitability.GOOD:
                    about.setdefault(str(c.advice), []).append(f"“{c.a}” to “{c.b}”")
        advice = [
            f"{joints[0]}{f' and {len(joints) - 1} more like it' if len(joints) > 1 else ''}: {text}"
            for text, joints in about.items()
        ]
        matched = self._match(state, project)
        missing = missing_tools(project, state["chosen"])
        asks = [*matched.unlisted, *(
            {"kind": "tool", "what": " or ".join(one.tools), "count": 1, "text": str(one), "tools": list(one.tools)} for one in missing
        )]
        refused = [ask for ask in asks if ask["what"] in state["refused"]]
        cannot = [f"{ask['text']} Change the design to use something else, or add it to your workshop."
                  for ask in refused if ask["kind"] != "tool"]
        asks = [ask for ask in asks if ask not in refused]
        if state["only_theirs"]:  # Then there is no point in asking whether to get anything.
            asks = [ask for ask in asks if ask["kind"] == "tool"]
            cannot = [f"{text} Change the design to use only what is there." for text in self._lacking(state, matched)]
        return _Built(room, shapes, project, parts, problems, to_do, missing, [*cannot, *advice], project.tips(), matched, asks)

    @staticmethod
    def _match(state: dict, project: Project) -> supplies.Matched:
        return supplies.match(project.stock, screws_needed(project), state["materials"], state["screws"])

    @staticmethod
    def _lacking(state: dict, matched: supplies.Matched) -> list[str]:
        return supplies.lacking(matched, (*state["materials"], *state["screws"]))

    # The workshop.

    def _kept(self, state: dict) -> dict[str, _Kept]:
        """Everything in the workshop, by a key that says what kind of thing it is."""
        kept, height = {}, state["shop"]["room"]["height"]
        for entry in state["tools"]:
            look = json.dumps({field: entry[field] for field in ("kind", "sizes", "model")})
            kept[f"tool:{entry['name']}"] = _Kept(
                entry, _tool_look(look, self.models)[1], lambda look=look: _tool_look(look, self.models)[0], look)
        for entry in state["materials"]:
            board, have = supplies.make_board(entry), entry["have"]
            kept[f"wood:{entry['name']}"] = _Kept(
                entry, workshop.wood_thing(board, have, height), boards=tuple(workshop.wood_at_rest(board, have, height)),
                to_buy=not have)
        for entry in state["screws"]:
            size = entry["length"], entry["diameter"], min(entry["have"], 7)
            kept[f"screws:{entry['name']}"] = _Kept(
                entry, workshop.screws_thing(entry["length"]), lambda size=size: workshop.screws_at_rest(*size),
                json.dumps(["screws", *size]), to_buy=not entry["have"])
        return kept

    def _arrange(self, state: dict) -> tuple[Room, dict[str, Solid], dict[str, _Kept], dict[str, workshop.Spot]]:
        shop, kept = state["shop"], self._kept(state)
        room, shapes = self._room(shop)
        places = {key: one.entry["place"] for key, one in kept.items() if one.entry.get("place")}
        if shop["shelf"]:
            places[workshop.SHELF] = shop["shelf"]
        spots = workshop.arrange(room, {key: one.thing for key, one in kept.items()}, places, shapes.values())
        return room, shapes, kept, spots

    def _settle(self, state: dict) -> None:
        """Remember where everything is, so that it stays there when something else moves."""
        _, _, kept, spots = self._arrange(state)
        for key, one in kept.items():
            one.entry["place"] = dict(spots[key].place)
        shelf = spots.get(workshop.SHELF)
        state["shop"]["shelf"] = dict(shelf.place) if shelf else None

    @staticmethod
    def _not_owned(state: dict) -> list[str]:
        owned = {entry["kind"] for entry in state["tools"]}
        return [kind for kind in tool_shelf.KINDS if kind not in owned]

    def _tool_entry(self, state: dict, name: str) -> dict:
        for entry in state["tools"]:
            if entry["name"] == name:
                return entry
        raise ValueError(f"There is no tool called {name!r}")

    def _design_key(self, state: dict) -> str:
        tools = [(job, self._tool_entry(state, name)) for job, name in sorted(state["chosen"].items())]
        facts = json.dumps([state["plan"], [
            # Not where it is kept, or any clamps beyond what a step can use.
            [job, *(entry[field] for field in ("name", "kind", "sizes", "model")), min(entry.get("have", 1), MOST_AT_ONCE)]
            for job, entry in (*tools, *((job, entry) for job in tool_shelf.USES_ALL for entry in self._others(state, job)))
        ]])
        return hashlib.sha256(facts.encode()).hexdigest()

    @staticmethod
    def _others(state: dict, job: str) -> list[dict]:
        """Instructions can use every bench and clamp, not only the first choice."""
        first = state["chosen"].get(job)
        return [e for e in state["tools"] if tool_shelf.JOB_OF[e["kind"]] == job and e["name"] != first]

    def _booklet_key(self, state: dict, built: _Built) -> str:
        owned = built.matched.owned
        return self._design_key(state) + json.dumps([built.matched.names, sorted(owned.boards), sorted(owned.screws.items())])

    def _make_project(self, state: dict) -> Project | None:
        if state["plan"] is None:
            return None
        key = self._design_key(state)
        if self._project[0] != key:
            chosen = {
                job: tool_shelf.make_tool(self._tool_entry(state, name), self.models)
                for job, name in state["chosen"].items()
            }
            others = {
                job: [tool_shelf.make_tool(entry, self.models) for entry in self._others(state, job)]
                for job in tool_shelf.USES_ALL
            }
            toolbox = tool_shelf.make_toolbox(chosen, others)
            # Without a saw, still draw the design as if there were one, and say what is missing.
            saw = chosen.get("saw") or TenonSaw(tool_shelf.STARTING_KERF)
            project = build_project(state["plan"], toolbox=toolbox, saw=saw)
            if not project.parts:
                raise ValueError("This design has no parts. Say where each piece goes")
            self._project = key, project
        return self._project[1]

    @staticmethod
    def warm_up() -> None:
        """Build something, because PyTorch is several times slower the first time it does each thing."""
        project = build_project(json.loads(EXAMPLE.read_text(encoding="utf-8")))
        clashes(stand(project.parts, 0, 0, 0), Room(2000, 1400, 2200, 300).solids)

    # Changing things.

    def do(self, name: str, arguments: Mapping | None = None) -> str | bytes:
        """Do one of ``actions``. Raises ``ValueError``, in plain English, if it can't."""
        if name not in self.actions:
            raise ValueError(f"There is no action called {name!r}")
        arguments = {} if arguments is None else arguments
        check(arguments, self.actions[name].schema)
        return self.actions[name].run(self, **copy.deepcopy(dict(arguments)))

    def do_for_ai(self, name: str, arguments: Mapping | None = None) -> str | bytes:
        """As ``do``, but only what an AI may do. It must sketch before it makes or changes a design."""
        action = self.actions.get(name)
        if action is None or not action.for_ai:
            raise ValueError(f"There is no tool called {name!r}")
        with self._lock:
            built = self._built
            unfinished = built.project is not None and (
                built.problems or built.to_do or built.missing or built.advice or built.tips
            )
            if action.from_sketch and not self._state["picked"] and not unfinished:
                raise ValueError(
                    "Sketch this first with sketch_idea, even if it is a small change, and let the person choose it. "
                    "Designs can only be made from a sketch that they have chosen"
                )
        return self.do(name, arguments)

    @property
    def picked(self) -> str:
        """The name of the sketch that should be made next, if any."""
        return self._state["picked"]

    def _stand_inside(self, state: dict, name: str, low, high) -> dict:
        """Where something with these lowest and highest points goes to be inside a space."""
        space = next((s for s in state["spaces"] if s["name"] == name), None)
        if space is None:
            known = ", ".join(s["name"] for s in state["spaces"]) or "none yet, so use add_space first"
            raise ValueError(f"There is no space called {name!r}. There are: {known}")
        wide, deep, tall = (b - a for a, b in zip(low, high))
        for size, most, word in ((wide, space["width"], "wide"), (tall, space["height"], "high")):
            if size > most + CLASH_TOLERANCE:
                raise ValueError(
                    f"This is {size:.0f} mm {word}, but {name!r} is only {most:.0f} mm {word}. Make it a few "
                    "millimetres smaller than the space, so that it can slide in"
                )
        first, last = scene.space_box(state["room"], space)
        if space["wall"] == "back":
            return {"middle": (first[0] + last[0]) / 2, "back": last[1], "bottom": first[2], "turn": 0.0}
        return {"middle": last[0] - deep / 2, "back": (first[1] + last[1] + wide) / 2, "bottom": first[2], "turn": -90.0}

    def _stand_on(self, state: dict, name: str, low, high) -> dict:
        """Where something with these lowest and highest points goes to be in the middle of a shape's top."""
        entry = next((s for s in state["shapes"] if s["name"] == name), None)
        if entry is None:
            known = ", ".join(s["name"] for s in state["shapes"]) or "none yet, so use add_shape first"
            raise ValueError(f"There is no shape called {name!r}. There are: {known}")
        if entry["kind"] == "slope":
            raise ValueError(f"{name!r} has no flat top to stand on")
        corners = _shape_solid(entry).corners
        first, last = corners.amin(0).tolist(), corners.amax(0).tolist()
        return {
            "middle": (first[0] + last[0]) / 2, "back": (first[1] + last[1] + high[1] - low[1]) / 2,
            "bottom": last[2], "turn": 0.0,
        }

    def _commit(self, state: dict, built: _Built | None = None) -> None:
        """Keep a changed state, unless something in it is impossible.

        Give ``built`` if the change can't affect it, because working it out is slow."""
        with self._lock:
            self._settle(state)
            built = built or self._build(state)
            self._undo = [*self._undo, self._state][-_UNDO_STEPS:]
            self._redo = []
            self._show(state, built)

    def _show(self, state: dict, built: _Built) -> None:
        if any(state[field] != self._state[field] for field in _WORKSHOP_FIELDS):
            self._save_workshop(state)
        self._state, self._built = state, built
        design = {field: value for field, value in state.items() if field not in _WORKSHOP_FIELDS}
        _save(self._file, json.dumps(design, indent=1))
        self._tell()

    def _tell(self) -> None:
        with self._changed:
            self.version += 1
            self._changed.notify_all()

    def wait(self, version: int, seconds: float) -> int:
        """Wait until something changes after ``version``, then return the new version."""
        with self._changed:
            self._changed.wait_for(lambda: self.version != version, seconds)
            return self.version

    def _copy(self) -> dict:
        return copy.deepcopy(self._state)

    def _summary(self, start: str) -> str:
        built = self._built
        lines = [start]
        lines += [f"PROBLEM: {problem['text']} ({', '.join(problem['parts'])})" for problem in built.problems]
        if built.project is not None:
            if built.to_do:
                lines.append(f"STILL TO DO: {built.to_do}")
            lines += [
                f"MISSING TOOL: {missing} Change the design to do without it, or ask the person whether "
                "they have one or could get one." for missing in built.missing
            ]
            lines += [f"ADVICE: {advice}" for advice in built.advice]
            lines += [f"TIP: {tip}" for tip in built.tips]
            lines += [
                f"ASKING THEM: {ask['text']} The page is asking the person whether to add it, so don't add it yourself. "
                "Just mention that the design needs it." for ask in built.asks if ask["kind"] != "tool"
            ]
            if not (built.problems or built.to_do or built.missing or built.advice or built.tips):
                lines.append("There are no problems.")
        return "\n".join(lines)

    @_action("See the room, the design, the wood, screws and tools in their workshop, and any problems. Start here.", read_only=True)
    def describe(self) -> str:
        with self._lock:
            state, built = self._state, self._built
            design = None
            if built.project is not None:
                low, high = _bounds(built.parts)
                design = {
                    "plan": state["plan"], "stands_at": state["stand"],
                    "fills_from": [round(v, 1) for v in low], "to": [round(v, 1) for v in high],
                    "as_a_sketch": scene.rough_shapes(built.project.parts),
                }
            chosen = set(state["chosen"].values())
            tools = [
                {"name": e["name"], "kind": e["kind"], "in_use": e["name"] in chosen,
                 "sizes": {**tool_shelf.usual_sizes(e["kind"]), **e["sizes"]}, **({"have": e["have"]} if "have" in e else {})}
                for e in state["tools"]
            ]
            facts = {key: state[key] for key in ("room", "shapes")}
            facts["spaces"] = [
                {**space, "fills_from": low, "to": high}
                for space in state["spaces"] for low, high in [scene.space_box(state["room"], space)]
            ]
            if state["ideas"]:
                facts["sketches"] = {"chosen": state["picked"] or None, "all": state["ideas"]}
            shop = state["shop"]
            return self._summary(json.dumps({
                **facts, "design": design,
                "wood_in_their_workshop": [{k: v for k, v in e.items() if k != "place"} for e in state["materials"]] or "Not said yet",
                "screws_in_their_workshop": [{k: v for k, v in e.items() if k != "place"} for e in state["screws"]] or "Not said yet",
                "tools_in_their_workshop": tools, "tools_they_do_not_have": self._not_owned(state),
                "they_can_not_get": state["refused"], "only_use_what_they_have": state["only_theirs"],
                "workshop_room": {**shop["room"], "things": [entry["name"] for entry in (*shop["shapes"], *shop["spaces"])]},
            }))

    @_action(
        "Get a picture of the room and the design, from the front left.",
        {"close_up": _note({"type": "boolean"}, "True to look at just the design. False for the whole room.")},
        read_only=True,
    )
    def draw_picture(self, close_up: bool = False) -> bytes:
        built = self._built
        return scene.picture(built.room, built.shapes, built.parts, close_up=close_up)

    @_action(
        "Read how to write a design. Do this before your first save_design, because many apps cut the "
        "server's instructions short.", read_only=True,
    )
    def read_guide(self) -> str:
        return GUIDE

    @_action("Get a complete example of a design's plan, for a pair of shelves.", read_only=True)
    def example_design(self) -> str:
        return EXAMPLE.read_text(encoding="utf-8")

    @_action(
        "Change the size of the room, or how thick its walls are. Everything in it stays the same "
        "distance from the corner.",
        {**{name: _SIZE for name in _ROOM_FIELDS}, **_IN_WORKSHOP},
    )
    def set_room(self, in_workshop: bool = False, **changes: float) -> str:
        with self._lock:
            state = self._copy()
            area = self._area(state, in_workshop)
            wider = changes.get("width", area["room"]["width"]) - area["room"]["width"]
            deeper = changes.get("depth", area["room"]["depth"]) - area["room"]["depth"]
            area["room"].update(changes)
            for entry in area["shapes"]:
                entry["x"], entry["y"] = entry["x"] + wider, entry["y"] + deeper
            if in_workshop:
                for entry in state["tools"]:
                    if entry["place"]["on"] == "floor":
                        entry["place"]["x"] += wider
                        entry["place"]["y"] += deeper
                self._commit(state, self._built)
                return "The workshop's room has changed."
            for stands in (state["stand"], *(idea["stand"] for idea in state["ideas"])):
                stands["middle"] += wider
                stands["back"] += deeper
            self._commit(state)
            return self._summary("The room has changed.")

    @staticmethod
    def _area(state: dict, in_workshop: bool) -> dict:
        """The room, shapes and spaces of the workshop, or of the room that the design is for."""
        return state["shop"] if in_workshop else state

    def _commit_room(self, state: dict, in_workshop: bool, done: str) -> str:
        self._commit(state, self._built if in_workshop else None)
        return done if in_workshop else self._summary(done)

    def _free_name(self, area: dict, wanted: str | None, usual: str) -> str:
        taken = {entry["name"] for entry in (*area["shapes"], *area["spaces"])}
        taken |= {"floor", "ceiling", "back wall", "right wall"}
        if wanted is not None:
            wanted = wanted.strip()
            if wanted in taken:
                raise ValueError(f"There is already something called {wanted!r}")
            return wanted
        if len(taken) > MOST_THINGS:
            raise ValueError("The room is full. Remove something first")
        return next(name for n in range(1, 1000) if (name := usual if n == 1 else f"{usual} {n}") not in taken)

    @_action(
        "Add something that the wood must not pass through, such as a cupboard, pipe or sloping ceiling.",
        {"kind": {"type": "string", "enum": ["box", "cylinder", "slope"]}, "name": _NAME,
         **{field: _THING[field] for field in _SHAPE_FIELDS}, **_IN_WORKSHOP},
        ("kind", "width", "height"),
    )
    def add_shape(self, kind: str, width: float, height: float, depth: float | None = None,
                  name: str | None = None, x: float | None = None, y: float | None = None,
                  z: float = 0.0, turn: float = 0.0, upside_down: bool = False, in_workshop: bool = False) -> str:
        with self._lock:
            state = self._copy()
            area = self._area(state, in_workshop)
            depth = width if depth is None or kind == "cylinder" else depth
            name = self._free_name(area, name, kind.capitalize())
            room = area["room"]
            area["shapes"].append({
                "name": name, "kind": kind, "width": width, "depth": depth, "height": height,
                # Out in the open, unless told otherwise.
                "x": max(0.0, room["width"] * 0.25 - width / 2) if x is None else x,
                "y": max(0.0, room["depth"] * 0.4 - depth / 2) if y is None else y,
                "z": z, "turn": turn, "upside_down": upside_down,
            })
            return self._commit_room(state, in_workshop, f"Added {name!r}.")

    @_action(
        "Carve a space into a wall, such as an alcove. If it is as deep as the wall is thick, it goes "
        "right through, like a window.",
        {"name": _NAME, **{field: _THING[field] for field in _SPACE_FIELDS}, **_IN_WORKSHOP},
        ("wall", "width", "height", "depth"),
    )
    def add_space(self, wall: str, width: float, height: float, depth: float, name: str | None = None,
                  from_corner: float | None = None, up: float = 0.0, in_workshop: bool = False) -> str:
        with self._lock:
            state = self._copy()
            area = self._area(state, in_workshop)
            name = self._free_name(area, name, "Alcove")
            long = area["room"]["width" if wall == "back" else "depth"]
            area["spaces"].append({
                "name": name, "wall": wall, "from_corner": max(0.0, (long - width) / 2) if from_corner is None else from_corner,
                "up": up, "width": width, "height": height, "depth": depth,
            })
            return self._commit_room(state, in_workshop, f"Added {name!r}.")

    def _find(self, area: dict, name: str) -> tuple[list, dict]:
        for things in (area["shapes"], area["spaces"]):
            for entry in things:
                if entry["name"] == name:
                    return things, entry
        raise ValueError(f"There is nothing called {name!r} in the room")

    @_action(
        "Move, resize or rename a shape or space. Give only what should change.",
        {"name": _NAME, "new_name": _NAME, **_THING, **_IN_WORKSHOP}, ("name",),
    )
    def change_thing(self, name: str, new_name: str | None = None, in_workshop: bool = False, **changes) -> str:
        with self._lock:
            state = self._copy()
            area = self._area(state, in_workshop)
            _, entry = self._find(area, name)
            for field in changes:
                if field not in entry:
                    raise ValueError(f"{name!r} has no {field.replace('_', ' ')}")
            entry.update(changes)
            if entry.get("kind") == "cylinder":
                entry["depth"] = entry["width"] = changes.get("width", changes.get("depth", entry["width"]))
            if new_name is not None and new_name.strip() != name:
                entry["name"] = self._free_name(area, new_name, name)
            return self._commit_room(state, in_workshop, f"Changed {entry['name']!r}.")

    @_action("Remove a shape or space from the room.", {"name": _NAME, **_IN_WORKSHOP}, ("name",))
    def remove_thing(self, name: str, in_workshop: bool = False) -> str:
        with self._lock:
            state = self._copy()
            things, entry = self._find(self._area(state, in_workshop), name)
            things.remove(entry)
            return self._commit_room(state, in_workshop, f"Removed {name!r}.")

    # Rough sketches, to agree on an idea before spending time on a design.

    @_action(
        "Quickly sketch one rough idea in pencil. Always do this before making or changing a design. The "
        "person sees it straight away, drawn over any design they have, so sketch the whole piece as it would be. Use only the main shapes: no joints, cuts or screws, and it needn't be exact. Call it once "
        f"for each idea, up to {MOST_IDEAS}, then call wait_for_choice.",
        {
            "name": _note(_NAME, "A short name that tells the ideas apart"),
            "about": _note({"type": "string", "maxLength": 90}, "A few words on what is good about it"),
            "boxes": {"type": "array", "items": _SIX, "maxItems": MOST_THINGS,
                      "description": "Boards, each [x, y, z, width, depth, height]: its left front bottom corner, then its size"},
            "lines": {"type": "array", "items": _SIX, "maxItems": MOST_THINGS,
                      "description": "Sloping pieces, each [x, y, z, x, y, z]: its two ends"},
            "fresh": _note({"type": "boolean"}, "True for the first of a new set, which clears away the old ones"),
            "inside": _INSIDE, "on": _ON,
            **{field: _note(schema, f"Where it stands: {schema['description']}") for field, schema in _STAND.items()},
            "bottom": _note(_PLACE, "Where it stands: how high z = 0 in the sketch is above the floor"),
        },
        ("name",),
    )
    def sketch_idea(self, name: str, about: str = "", boxes: list | None = None, lines: list | None = None,
                    fresh: bool = False, inside: str | None = None, on: str | None = None, **stands: float) -> str:
        with self._lock:
            state, name, boxes, lines = self._copy(), name.strip(), boxes or [], lines or []
            if not boxes and not lines:
                raise ValueError("There is nothing to sketch. Give some boxes or lines")
            if inside is not None and on is not None:
                raise ValueError("Use inside or on, not both")
            for index, box in enumerate(boxes, 1):
                if min(box[3:]) <= 0:
                    raise ValueError(f"Box {index} must have a width, depth and height of more than 0")
            if fresh:
                state["ideas"] = []
            if state["picked"] == name or fresh:
                state["picked"] = ""
            points = [[p + s for p, s in zip(box[:3], extra)] for box in boxes for extra in ((0, 0, 0), box[3:])]
            points += [end for line in lines for end in (line[:3], line[3:])]
            low, high = [min(axis) for axis in zip(*points)], [max(axis) for axis in zip(*points)]
            stand_at = {**state["stand"], **stands}
            if "bottom" not in stands:
                # Measure from where the design they have is measured from, or from the floor.
                design = self._built.project
                stand_at["bottom"] = 0.0 if design is None else stand_at["bottom"] - _bounds(design.parts)[0][2]
            if inside is not None:
                # Anything between the bottom of the space and the lowest board counts too.
                stand_at = self._stand_inside(state, inside, [low[0], low[1], min(low[2], 0.0)], high)
                stand_at["bottom"] -= min(low[2], 0.0)
            elif on is not None:
                stand_at = self._stand_on(state, on, low, high)
                stand_at["bottom"] -= low[2]
            stand_at["bottom"] += low[2]
            idea = {"name": name, "about": about.strip(), "boxes": boxes, "lines": lines, "stand": stand_at, "on": on}
            names = [other["name"] for other in state["ideas"]]
            if name in names:
                state["ideas"][names.index(name)] = idea
            elif len(names) >= MOST_IDEAS:
                raise ValueError(f"There are already {MOST_IDEAS} sketches. Use fresh to start a new set")
            else:
                state["ideas"].append(idea)
            self._commit(state, self._built)
            outline = scene.idea_outline(idea)
            across = zip(*(point for shape in (*outline["boxes"], *outline["lines"]) for point in shape))
            fills = ", ".join(f"{axis} {min(values):.0f} to {max(values):.0f}" for axis, values in zip("xyz", across))
            return f"Sketched {name!r}. In the room it fills {fills}. Sketches so far: {', '.join(i['name'] for i in state['ideas'])}."

    def _brief(self) -> str:
        """What to make, once a sketch has been chosen."""
        state = self._state
        idea = next(idea for idea in state["ideas"] if idea["name"] == state["picked"])
        return (
            f"They chose this sketch: {json.dumps(idea)}\nNow make it: with edit_design if it is a change to the "
            "design they have, or with save_design if it is something new. Keep its look and overall size, but correct "
            "anything that couldn't be built. It will stand where the sketch does, so there is no need to move it."
        )

    @_action("Choose which sketch to make, if the person told you instead of pressing its button.", {"name": _NAME}, ("name",))
    def choose_idea(self, name: str) -> str:
        with self._lock:
            state = self._copy()
            if not any(idea["name"] == name for idea in state["ideas"]):
                known = ", ".join(idea["name"] for idea in state["ideas"]) or "none yet"
                raise ValueError(f"There is no sketch called {name!r}. There are: {known}")
            if state["picked"] != name:
                state["picked"] = name
                self._commit(state, self._built)
            return self._brief()

    @_action(
        f"Wait up to {CHOOSING_TIME:.0f} seconds for the person to press the button on the sketch they like.",
        read_only=True,
    )
    def wait_for_choice(self) -> str:
        with self._changed:
            if not self._state["ideas"]:
                raise ValueError("There are no sketches to choose from. Use sketch_idea first")
            self._changed.wait_for(lambda: self._state["picked"] or not self._state["ideas"], CHOOSING_TIME)
            if self._state["picked"]:
                return self._brief()
            if not self._state["ideas"]:
                return "They put the sketches away. Ask what they would like instead."
            return "They haven't chosen yet. Stop here, and ask them to tell you which one they like or what to change."

    @_action("Put the sketches away.", for_ai=False)
    def clear_ideas(self) -> str:
        with self._lock:
            state = self._copy()
            state["ideas"], state["picked"] = [], ""
            self._commit(state, self._built)
            return "Put the sketches away."

    @staticmethod
    def _use_sketch(state: dict) -> str | None:
        """Stand the design where the chosen sketch was, and put the sketches away. Returns the name of
        what it stands on, if anything."""
        on = None
        for idea in state["ideas"]:
            if idea["name"] == state["picked"]:
                state["stand"], on = idea["stand"], idea.get("on")
        state["ideas"], state["picked"] = [], ""
        return on

    def _commit_design(self, state: dict) -> None:
        """Keep a design that was against the right wall there, even if its width changes."""
        if self._built.parts and self._state["stand"] == state["stand"]:
            wall = self._state["room"]["width"]
            if abs(_bounds(self._built.parts)[1][0] - wall) < 0.5:
                project = self._make_project(state)
                right = _bounds(stand(project.parts, **state["stand"]))[1][0]
                state["stand"]["middle"] += wall - right
        self._commit(state)

    def _being_changed(self) -> tuple:
        return self._state["plan"], self._state["picked"]

    def _save_plan(self, state: dict, plan: dict, *, strict: bool = True) -> None:
        """Keep a plan as the design. If it can't be built, keep it as a draft instead, because sending all
        of a plan again to fix one mistake is slow. ``strict`` keeps to what they have, if they asked for that."""
        state["plan"] = plan
        on = self._use_sketch(state)
        try:
            if any(shape["name"] == on for shape in state["shapes"]):
                # The design may not be quite the size of its sketch, so put it in the middle again.
                state["stand"] = self._stand_on(state, on, *_bounds(self._make_project(state).parts))
            if strict and state["only_theirs"]:
                lacking = self._lacking(state, self._match(state, self._make_project(state)))
                if lacking:
                    raise ValueError(
                        f"They want to use only the wood and screws that they have. {' '.join(lacking)} If that is impossible, "
                        "tell them why instead"
                    )
            self._commit_design(state)
        except ValueError as error:
            self._draft = None
            if not can_edit(plan):
                raise
            self._draft = plan, self._being_changed()
            raise ValueError(
                f"{error}.\nSo the design hasn't changed, but everything you sent is kept in a draft. Don't send any of it "
                "again: use edit_design, which now changes the draft, and give only what fixes everything above"
            ) from error
        self._draft = None

    @_action(
        "Save a design, replacing the last one. It must be a complete plan, so use edit_design for "
        "changes. See the server's "
        "instructions for its fields, or example_design for an example.",
        {"plan": {"type": "object"}}, ("plan",), from_sketch=True,
    )
    def save_design(self, plan: dict) -> str:
        with self._lock:
            self._save_plan(self._copy(), plan)
            low, high = _bounds(self._built.parts)
            size = " x ".join(f"{b - a:.0f}" for a, b in zip(low, high))
            return self._summary(f"Saved. In the room it is {size} mm (left to right, front to back, up).")

    @_action(
        "Change some of the design's named sizes, leaving the rest of the plan alone.",
        {"sizes": {"type": "object"}}, ("sizes",), for_ai=False,  # AIs have edit_design.
    )
    def change_sizes(self, sizes: dict) -> str:
        with self._lock:
            state = self._copy()
            if state["plan"] is None:
                raise ValueError("There is no design yet")
            for name, value in sizes.items():
                if name not in state["plan"].get("sizes", {}):
                    raise ValueError(f"The design has no size called {name!r}")
                state["plan"]["sizes"][name] = value
            self._commit_design(state)
            return self._summary("Changed the design.")

    @_action(
        "Change parts of the design without sending all of it again. This is the quick way to fix problems. "
        "Everything is changed together, and names and numbers mean the plan as it was before. If a plan was "
        "refused, this changes the draft of it.",
        {
            "name": _NAME,
            "sizes": _note({"type": "object"}, "Named sizes to change or add. null removes one. Put a new size before an old one that uses it."),
            "mirror": {"type": "object"},
            "change": _each("Entries to change", {
                "list": _LIST, "which": _WHICH, "set": _note({"type": "object"}, "Only the fields that change"),
            }, ("list", "which", "set")),
            "add": _each("Entries to add", {
                "list": _LIST, "entry": {"type": "object"}, "before": {**_WHICH, "description": "The entry to put it before. Leave out for the end."},
            }, ("list", "entry")),
            "remove": _each("Entries to remove", {"list": _LIST, "which": _WHICH}, ("list", "which")),
        },
        from_sketch=True,
    )
    def edit_design(self, **changes) -> str:
        with self._lock:
            # A draft is no use once the design or the chosen sketch has changed.
            draft = self._draft[0] if self._draft and self._draft[1] == self._being_changed() else None
            plan = draft or self._state["plan"]
            if plan is None:
                raise ValueError("There is no design yet. Use save_design to make one")
            if not any(changes.values()):
                raise ValueError("Say what to change")
            self._save_plan(self._copy(), edit_plan(plan, **changes))
            return self._summary("Changed the design.")

    @_action("Stand the finished design somewhere else in the room.", {"inside": _INSIDE, "on": _ON, **_STAND})
    def move_design(self, inside: str | None = None, on: str | None = None, **changes: float) -> str:
        with self._lock:
            state = self._copy()
            if inside is not None and on is not None:
                raise ValueError("Use inside or on, not both")
            if inside is not None or on is not None:
                if self._built.project is None:
                    raise ValueError("There is no design to move yet")
                place = self._stand_on if inside is None else self._stand_inside
                changes = place(state, on if inside is None else inside, *_bounds(self._built.project.parts))
            state["stand"].update(changes)
            self._commit(state)
            return self._summary("Moved the design.")

    @_action("Remove the design from the room.")
    def remove_design(self) -> str:
        with self._lock:
            state = self._copy()
            state["plan"] = None
            self._commit(state)
            return "Removed the design."

    @_action("Remove the design and any sketches, to start again. The room and the workshop stay.", for_ai=False)
    def start_again(self) -> str:
        with self._lock:
            state = self._copy()
            if state["plan"] is None and not state["ideas"]:
                raise ValueError("There is no design to remove")
            state["plan"], state["ideas"], state["picked"] = None, [], ""
            self._commit(state)
            self._draft = None
            return "Removed the design."

    @_action("Try the example design.", for_ai=False)
    def load_example(self) -> str:
        with self._lock:
            self._save_plan(self._copy(), json.loads(EXAMPLE.read_text(encoding="utf-8")), strict=False)
            return self._summary("Added the example.")

    @_action(
        "Say whether designs may use only the wood and screws that the person already has. Turn it on if they ask for "
        "that, and off if they say that they can buy more.",
        {"on": {"type": "boolean"}}, ("on",),
    )
    def use_only_theirs(self, on: bool) -> str:
        with self._lock:
            state = self._copy()
            state["only_theirs"] = on
            self._commit(state)
            return self._summary("Designs will use only what they have." if on else "Designs can use wood and screws that they would need to get.")

    @_action("Choose which tool to use for its job. For benches and clamps, this is the one to use first.", {"name": _NAME}, ("name",))
    def choose_tool(self, name: str) -> str:
        with self._lock:
            state = self._copy()
            entry = self._tool_entry(state, name)
            state["chosen"][tool_shelf.JOB_OF[entry["kind"]]] = name
            self._commit(state)
            return self._summary(f"Now using {name!r}.")

    @_action(
        "Add a tool to the person's workshop, and use it. Only add tools that they say they have. If "
        "another would help, ask them first. Leave out the name and sizes for an ordinary one. They may have "
        "more than one bench or kind of clamp, and instructions use them all, so add each one. Ask how many clamps they have too. Sizes are in millimetres: "
        + "; ".join(
            f"{kind}: {', '.join(tool_shelf.size_names(kind)) or 'no sizes'}" for kind in tool_shelf.KINDS
        ) + ".",
        {
            "kind": {"type": "string", "enum": list(tool_shelf.KINDS)},
            "name": _note(_NAME, "What the person calls it, if they have a name for it"),
            "sizes": {"type": "object"},
            "model": _note({"type": "string"}, "Leave this out. The page uses it for CAD models."),
            "have": _note(_HAVE, "Only for clamps: how many of this kind they have. 1 is the default"),
        },
        ("kind",),
    )
    def add_tool(self, kind: str, name: str | None = None, sizes: dict | None = None,
                 model: str | None = None, have: float = 1) -> str:
        with self._lock:
            state, sizes = self._copy(), sizes or {}
            taken = {entry["name"] for entry in state["tools"]}
            if name is not None:
                name = name.strip()
            elif tool_shelf.JOB_OF[kind] == "bench":
                # People often have two alike.
                name = next(n for i in range(1, 1000) if (n := kind if i == 1 else f"{kind} {i}") not in taken)
            else:
                name = kind
            if name in taken:
                raise ValueError(f"There is already a tool called {name!r}. Give this one another name")
            if name in tool_shelf.KINDS and name != kind:
                raise ValueError(f"{name!r} is another kind of tool. Give this one another name")
            if len(state["tools"]) >= MOST_THINGS:
                raise ValueError("There are too many tools. Remove one first")
            known = tool_shelf.size_names(kind)
            check(sizes, {
                "type": "object", "additionalProperties": False,
                "properties": {size: _note(_SIZE, text) for size, text in known.items()},
            })
            if model is not None and not (re.fullmatch("[0-9a-f]{16}", model) and (self.models / f"{model}.step").exists()):
                raise ValueError("Add the CAD model again, because it wasn't saved")
            if any(name == entry["name"] for entry in (*state["materials"], *state["screws"])):
                raise ValueError(f"Some of your wood or screws are called {name!r}. Give this tool another name")
            entry = {**tool_shelf.standard_tool(kind), "name": name, "sizes": sizes, "model": model}
            if "have" in entry:
                entry["have"] = self._enough(have)
            elif have != 1:
                raise ValueError(f"Add one {kind} at a time. Only clamps are counted")
            tool_shelf.make_tool(entry, self.models)
            job = tool_shelf.JOB_OF[kind]
            first = tool_shelf.takes_over(entry, self._tool_entry(state, state["chosen"][job]) if job in state["chosen"] else None)
            state["tools"].append(entry)
            if first:
                state["chosen"][job] = name
            state["refused"] = [what for what in state["refused"] if kind not in what.split(" or ")]
            self._commit(state)
            return self._summary(f"Added {name!r}, and now using it." if first else f"Added {name!r}, for when {state['chosen'][job]!r} doesn't fit.")

    @_action("Take a tool out of the workshop, because the person doesn't have it.", {"name": _NAME}, ("name",))
    def remove_tool(self, name: str) -> str:
        with self._lock:
            state = self._copy()
            entry = self._tool_entry(state, name)
            state["tools"].remove(entry)
            job = tool_shelf.JOB_OF[entry["kind"]]
            if state["chosen"][job] == name:
                others = [e["name"] for e in state["tools"] if tool_shelf.JOB_OF[e["kind"]] == job]
                if others:
                    state["chosen"][job] = others[0]
                else:
                    del state["chosen"][job]
            self._commit(state)
            return self._summary(f"Removed {name!r}.")

    @_action(
        "Add wood to the person's workshop. Designs should then be made from the wood there. Only add wood that "
        "they say they have or can buy. A name such as 1x2 is not the real size. The usual planed sizes in the US, in millimetres: "
        + "; ".join(f"{name} is {s['thickness']:g} thick and {s['width']:g} wide" for name, s in supplies.COMMON.items())
        + ". They differ elsewhere, so ask the person to measure theirs if they can.",
        {
            "name": _note(_NAME, "What to ask for in the shop, such as: 1x2, 1.8 m"),
            "length": _note(_SIZE, "Along the grain"), "width": _SIZE, "thickness": _SIZE,
            "wood": {"type": "string", "enum": list(SPECIES)},
            "have": _note(_HAVE, "How many boards they have already. 0 is the default, and means that they can buy it"),
        },
        ("name", "length", "width", "thickness"),
    )
    def add_material(self, name: str, length: float, width: float, thickness: float, wood: str = "pine", have: float = 0) -> str:
        with self._lock:
            state, name = self._copy(), name.strip()
            if any(entry["name"] == name for entry in (*state["materials"], *state["screws"], *state["tools"])):
                raise ValueError(f"There is already something called {name!r}. Change how many of it there are, or give this another name")
            if len(state["materials"]) >= MOST_THINGS:
                raise ValueError("There are too many kinds of wood. Remove one first")
            entry = {"name": name, "length": length, "width": width, "thickness": thickness, "wood": wood, "have": self._whole(have)}
            supplies.make_board(entry)
            state["materials"].append(entry)
            state["refused"] = [what for what in state["refused"] if what != supplies.wood_what(entry)]
            self._commit(state)
            return self._summary(f"Added {name!r} to their workshop.")

    @_action(
        "Add a box of wood screws to the person's workshop. Only add screws that they say they have or can buy.",
        {
            "length": _note({**_SIZE, "maximum": 300}, "From its head to its tip"), "diameter": {**_SIZE, "maximum": 20},
            "have": _note(_HAVE, "How many they have already. 0 is the default, and means that they can buy them"),
        },
        ("length", "diameter"),
    )
    def add_screws(self, length: float, diameter: float, have: float = 0) -> str:
        with self._lock:
            state, name = self._copy(), supplies.screws_name(length, diameter)
            if any(entry["name"] == name for entry in (*state["materials"], *state["screws"])):
                raise ValueError(f"There are already some {name}. Change how many there are instead")
            if len(state["screws"]) >= MOST_THINGS:
                raise ValueError("There are too many kinds of screw. Remove one first")
            state["screws"].append({"name": name, "length": length, "diameter": diameter, "have": self._whole(have)})
            state["refused"] = [what for what in state["refused"] if what != name]
            self._commit(state)
            return self._summary(f"Added {name} to their workshop.")

    @staticmethod
    def _whole(have: float) -> int:
        if have != int(have):
            raise ValueError("How many they have must be a whole number")
        return int(have)

    def _enough(self, have: float) -> int:
        if have < 1:
            raise ValueError("If they don't have this clamp, take it out of the workshop instead")
        return self._whole(have)

    def _supply(self, state: dict, name: str) -> tuple[list, dict]:
        for entries in (state["materials"], state["screws"]):
            for entry in entries:
                if entry["name"] == name:
                    return entries, entry
        raise ValueError(f"There is no wood or screws called {name!r}")

    @_action(
        "Say how many boards, screws or clamps of a kind the person has. 0 boards or screws means that they can buy them.",
        {"name": _NAME, "have": _HAVE}, ("name", "have"),
    )
    def set_amount(self, name: str, have: float) -> str:
        with self._lock:
            state = self._copy()
            tool = next((e for e in state["tools"] if e["name"] == name), None)
            if tool is not None:
                if "have" not in tool:
                    raise ValueError(f"Only clamps, wood and screws are counted. To have another {tool['kind']}, add it as a tool")
                tool["have"] = self._enough(have)
                state["refused"] = [what for what in state["refused"] if tool["kind"] not in what.split(" or ")]
                self._commit(state)
                return self._summary(f"They have {tool['have']} of {name!r}.")
            entries, entry = self._supply(state, name)
            entry["have"] = self._whole(have)
            if entries is state["materials"]:
                # A bigger bundle may no longer fit where it was.
                _, _, kept, spots = self._arrange(state)
                if workshop.in_the_way(f"wood:{name}", {key: one.thing for key, one in kept.items()}, spots):
                    entry["place"] = None
            self._commit(state)
            return self._summary(f"They have {entry['have']} of {name!r}.")

    @_action("Take a kind of wood or screw out of the workshop.", {"name": _NAME}, ("name",))
    def remove_material(self, name: str) -> str:
        with self._lock:
            state = self._copy()
            entries, entry = self._supply(state, name)
            entries.remove(entry)
            self._commit(state)
            return self._summary(f"Removed {name!r}.")

    @_action(
        "Move something in the workshop, by its key.",
        {
            "key": {"type": "string"}, "on": {"type": "string", "enum": list(_PLACES)}, "bench": {"type": "string"},
            "from_corner": _note(_PLACE, "On a wall: from the corner to its middle"), "up": _note(_PLACE, "On a wall: its bottom"),
            "x": _PLACE, "y": _PLACE, "turn": _PLACE,
        },
        ("key", "on"), for_ai=False,
    )
    def move_in_workshop(self, key: str, on: str, **place) -> str:
        with self._lock:
            state = self._copy()
            if set(place) != set(_PLACES[on]):
                raise ValueError(f"This place needs: {', '.join(_PLACES[on])}")
            place = {"on": on, **place}
            if key == workshop.SHELF and state["shop"]["shelf"]:
                state["shop"]["shelf"] = place
            else:
                kept = self._kept(state)
                if key not in kept:
                    raise ValueError("That isn't in the workshop any more")
                kept[key].entry["place"] = place
            spot = self._arrange(state)[3][key]
            if spot.place["on"] != on:
                raise ValueError("That can't go there")
            self._commit(state, self._built)
            return "Moved it."

    @_action("The person can't get something that the design needs.", {"what": {"type": "string"}}, ("what",), for_ai=False)
    def say_no(self, what: str) -> str:
        with self._lock:
            state = self._copy()
            if not any(ask["what"] == what for ask in self._built.asks):
                raise ValueError("The design doesn't need that any more")
            state["refused"].append(what)
            self._commit(state)
            return self._summary(f"They can't get {what}.")

    def _step(self, back: list[dict], forward: list[dict], nothing: str) -> str:
        with self._lock:
            if not back:
                raise ValueError(nothing)
            built = self._build(back[-1])
            forward.append(self._state)
            self._show(back.pop(), built)
            return self._summary("Done.")

    @_action("Undo the last change.")
    def undo(self) -> str:
        return self._step(self._undo, self._redo, "There is nothing to undo")

    @_action("Put back the last change that was undone.")
    def redo(self) -> str:
        return self._step(self._redo, self._undo, "There is nothing to redo")

    # Things only the page needs.

    def add_model(self, data: bytes) -> str:
        """Keep a CAD model for a tool, and return what to call it in ``add_tool``."""
        if not data.lstrip().startswith(b"ISO-10303-21"):
            raise ValueError("This isn't a STEP file. Look for a file that ends in .step or .stp")
        name = hashlib.sha256(data).hexdigest()[:16]
        path = self.models / f"{name}.step"
        with self._model_lock:
            if not path.exists():
                self.models.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                try:
                    write_triangles(path)
                except ImportError as error:
                    path.unlink()
                    raise ValueError(str(error)) from error
                except Exception as error:  # The CAD library raises many kinds.
                    path.unlink()
                    raise ValueError("This STEP file can't be read. Try exporting it again") from error
        return name

    def tool_picture(self, name: str) -> str:
        """Draw a tool in the workshop, or an ordinary one that could be added to it."""
        with self._lock:
            owned = any(entry["name"] == name for entry in self._state["tools"])
            if owned or name not in tool_shelf.KINDS:
                entry = self._tool_entry(self._state, name)
            else:
                entry = tool_shelf.standard_tool(name)
        tool = tool_shelf.make_tool(entry, self.models)
        return self._picture(
            tool.name, (json.dumps(entry["sizes"]).encode(), tool.cad.read_bytes()),
            lambda: tool_item(tool, vector(0, 0, 0)),
        )

    def board_picture(self, **sizes) -> str:
        """Draw some wood, whether or not it is in the workshop. It takes the same sizes as ``add_material``."""
        known = self.actions["add_material"].schema["properties"]
        names = ("length", "width", "thickness", "wood")
        check(sizes, {"type": "object", "properties": {name: known[name] for name in names}, "required": names, "additionalProperties": False})
        facts = json.dumps([sizes[name] for name in names])
        return self._picture("wood", (facts.encode(),), lambda: piece_item(shortened(supplies.make_board(sizes))))

    def screw_picture(self, **sizes) -> str:
        """Draw a box of screws. It takes the same sizes as ``add_screws``."""
        names = ("length", "diameter")
        known = self.actions["add_screws"].schema["properties"]
        check(sizes, {"type": "object", "properties": {name: known[name] for name in names}, "required": names, "additionalProperties": False})
        return self._picture(
            "screws", (json.dumps([sizes[name] for name in names]).encode(),), lambda: Item(workshop.screws_at_rest(**sizes, count=7)),
        )

    def mesh(self, look: str) -> bytes:
        """The triangles of something in the workshop, for the page. See ``scene.mesh_bytes``."""
        with self._lock:
            kept = self._kept(self._state).values()
        found = next((one for one in kept if one.mesh and one.look == look), None)
        if found is None:
            raise ValueError("That isn't in the workshop any more")
        return scene.mesh_bytes(found.mesh())

    def _picture(self, label: str, made_from: tuple[bytes, ...], item: Callable[[], Item]) -> str:
        """Draw something small. That is slow, so keep it until what it's made from changes."""
        parts = (label.encode(), repr(PICTURE).encode(), *made_from, _STYLE)
        key = hashlib.sha256(b"".join(hashlib.sha256(part).digest() for part in parts)).hexdigest()[:32]
        path = self.folder / "pictures" / f"{key}.svg"
        with self._picture_lock:
            if not path.exists():
                picture = Scene([item()]).svg(*PICTURE, label, margin=8, background=WHITE, smallest=30)
                _save(path, picture.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1))
            return path.read_text(encoding="utf-8")

    def make_booklet(self) -> None:
        """Start making the instructions. This takes a while, so watch ``view``."""
        with self._lock:
            built = self._built
            key = self._booklet_key(self._state, built)
            if built.project is None:
                raise ValueError("There is no design yet, so there is nothing to explain")
            if built.problems:
                raise ValueError(f"Fix this first: {built.problems[0]['text']}")
            if built.to_do:
                raise ValueError(f"The design isn't finished. {built.to_do}")
            if built.missing:
                raise ValueError(f"Your workshop is missing a tool. {built.missing[0]}")
            if self._booklet["state"] == "making" or (self._booklet["state"], self._booklet["key"]) == ("ready", key):
                return
            self._booklet = {"state": "making", "key": key, "html": "", "message": ""}
            self._tell()
        threading.Thread(target=self._write_booklet, args=(built, key), daemon=True).start()

    def _write_booklet(self, built: _Built, key: str) -> None:
        try:
            done = {"state": "ready", "key": key, "html": instructions_html(built.project, built.matched.names, built.matched.owned), "message": ""}
        except ValueError as error:
            done = {"state": "failed", "key": key, "html": "", "message": f"{error}."}
        except Exception as error:
            done = {"state": "failed", "key": key, "html": "", "message": "Something went wrong while drawing the instructions."}
            self._booklet = done
            self._tell()
            raise error
        self._booklet = done
        self._tell()

    @property
    def booklet(self) -> str:
        return self._booklet["html"]

    def view(self) -> dict:
        """Everything the page shows."""
        with self._lock:
            state, built = self._state, self._built
            booklet, key = self._booklet, self._booklet_key(state, built)
            items = self._room_items(built.room, built.shapes)
            design = None
            if built.project is not None:
                low, high = _bounds(built.parts)
                sizes = plan_sizes(state["plan"])
                given = state["plan"].get("sizes", {})
                design = {
                    "name": built.project.name, "stand": state["stand"], "low": low, "high": high,
                    # Sizes worked out from others would only confuse, so leave them out.
                    "sizes": [
                        {"name": name, "value": sizes[name].item()}
                        for name, value in given.items() if not isinstance(value, str)
                    ],
                    "parts": self._part_details(built),
                }
                items += [
                    {"name": name, "group": "wood", "corners": part.corners.tolist()}
                    for name, part in built.parts.items()
                ]
            return {
                "version": self.version, "room": state["room"], "shapes": state["shapes"],
                "spaces": state["spaces"], "items": items, "design": design,
                "ideas": [
                    {"name": idea["name"], "about": idea["about"], **scene.idea_outline(idea)} for idea in state["ideas"]
                ],
                "picked": state["picked"],
                "problems": built.problems, "to_do": built.to_do, "advice": built.advice,
                "missing": [{"text": str(one), "tools": one.tools} for one in built.missing],
                "asks": built.asks, "only_theirs": state["only_theirs"], "workshop": self._workshop_view(state), "uses": built.matched.uses,
                "undo": bool(self._undo), "redo": bool(self._redo),
                "booklet": {
                    "state": booklet["state"], "message": booklet["message"], "current": booklet["key"] == key,
                },
                "jobs": [
                    {
                        "title": title, "uses_all": job in tool_shelf.USES_ALL, "several": job == "bench", "counted": job in tool_shelf.COUNTED,
                        "kinds": [kind for kind, one in tool_shelf.JOB_OF.items() if one == job], "chosen": state["chosen"].get(job),
                        "tools": [
                            {"name": e["name"], "kind": e["kind"], "have": e.get("have"),
                             "sizes": [
                                 {"text": text, "value": {**tool_shelf.usual_sizes(e["kind"]), **e["sizes"]}[size]}
                                 for size, text in tool_shelf.size_names(e["kind"]).items()
                             ],
                             "use": tool_shelf.KINDS[e["kind"]].use, "safety": tool_shelf.KINDS[e["kind"]].safety}
                            for e in state["tools"] if tool_shelf.JOB_OF[e["kind"]] == job
                        ],
                    }
                    for job, (title, _) in tool_shelf.JOBS.items()
                ],
                "materials": state["materials"], "screws": state["screws"], "woods": list(SPECIES),
                "common_wood": [{"name": name, **sizes} for name, sizes in supplies.COMMON.items()],
                "common_screws": [{"diameter": diameter, "length": length} for diameter, length in supplies.COMMON_SCREWS],
                "workshop_file": str(self._workshop_file),
                "not_owned": self._not_owned(state),
                "sections": [
                    {"title": title, "about": about, "kinds": [kind for kind, job in tool_shelf.JOB_OF.items() if job in jobs]}
                    for title, about, jobs in tool_shelf.SECTIONS
                ],
                "kinds": [
                    {"name": kind, "several": tool_shelf.JOB_OF[kind] == "bench", "use": tool_shelf.KINDS[kind].use, "sizes": [
                        {"name": size, "text": text, "usual": tool_shelf.usual_sizes(kind)[size]}
                        for size, text in tool_shelf.size_names(kind).items()
                    ]}
                    for kind in tool_shelf.KINDS
                ],
            }

    def _room_items(self, room: Room, shapes: Mapping[str, Solid]) -> list[dict]:
        return [
            self._item("floor", "floor", scene.floor_quads(room)),
            *(self._item(f"{wall} wall", "wall", scene.wall_quads(room, wall)) for wall in ("back", "right")),
            *(self._item(name, "shape", scene.solid_quads(solid)) for name, solid in shapes.items()),
        ]

    def _workshop_view(self, state: dict) -> dict:
        """The workshop's room, and everything in it. The page fetches each ``mesh`` once."""
        room, shapes, kept, spots = self._arrange(state)
        items = self._room_items(room, shapes)
        for key, spot in spots.items():
            one = kept.get(key)
            if one is None:
                size = workshop.shelf_size(room)
                one = _Kept({"name": "Shelf"}, workshop.Thing("wall", size, size[:2]), boards=(workshop.shelf_at_rest(size),))
            items.append({
                "name": key, "group": "kept", "label": one.entry["name"], "kept": one.thing.kept, "size": one.thing.size,
                "top": one.thing.top, "to_buy": one.to_buy, "spot": [spot.x, spot.y, spot.z, spot.turn], "place": spot.place,
                "mesh": one.look or None, "boards": [[[round(v, 2) for v in p] for p in b.tolist()] for b in one.boards],
            })
        return {field: state["shop"][field] for field in ("room", "shapes", "spaces")} | {"items": items}

    @staticmethod
    def _item(name: str, group: str, quads: list[scene.Quad]) -> dict:
        shapes, owners = scene.triangles(quads)
        flat = [round(v, 3) for triangle in shapes for corner in triangle for v in corner]
        return {"name": name, "group": group, "triangles": flat, "owners": owners}

    @staticmethod
    def _part_details(built: _Built) -> dict[str, dict]:
        project = built.project
        cut_from = {step.piece: step for step in project.cuts}
        # Letters match the instructions, but only a finished design has those.
        shop = None if built.to_do else Workshop(project)
        details = {}
        for name, part in project.parts.items():
            board = part.board
            step = cut_from.get(board)
            joined = [
                {"to": c.b if c.a == name else c.a, "how": " and ".join(
                    [*(["glue"] if c.glued else []), *([f"{len(c.screws)} screw{'s' if len(c.screws) > 1 else ''}"] if c.screws else [])]
                ), "advice": str(c.advice)}
                for join in project.joins for c in join.connections if name in (c.a, c.b)
            ]
            details[name] = {
                "letter": shop.letter(name) if shop else "", "wood": board.wood.name,
                "length": board.length.item(), "width": board.width.item(), "thickness": board.thickness.item(),
                "from": step.stock if step else "", "joined": joined,
            }
        return details


Workspace.actions = {
    name: method.action for name, method in vars(Workspace).items() if hasattr(method, "action")
}
