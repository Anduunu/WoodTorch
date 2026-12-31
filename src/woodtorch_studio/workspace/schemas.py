from woodtorch.plan import PLAN_LISTS
from woodtorch_studio.workspace._note import _note

LARGEST = 20000.0  # Bigger than any room corner needs to be.
MOST_OWNED = 9999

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

_INSIDE = _note(_NAME, "The name of a space, such as an alcove, to stand it in. This works out the rest, so give nothing else")
_ON = _note(_NAME, "The name of a shape in the room, such as a table, to stand it on, in the middle of its top. This works out the rest, so give nothing else")
_STAND = {
    "middle": _note(_PLACE, "x of its middle, from left to right"),
    "back": _note(_PLACE, "y of its furthest back point. A bigger y is further back, so this is the middle plus half the depth"),
    "bottom": _note(_PLACE, "z of its lowest point"),
    "turn": _note(_PLACE, "Degrees anticlockwise from above. -90 puts its back against the right wall."),
}
