"""Works out where things go in a workshop: benches on the floor, hand tools on the walls, small
things on a worktop, and wood leaning against a wall. Everything is at its real size.

This is for drawing only, so it uses ordinary numbers. Each thing is described at rest, with
the middle of its bottom at the origin. For things that go against a wall, that is the middle
of its back, and it comes forward along -y.
"""

from woodtorch.workshop.arranging.arrange import arrange
from woodtorch.workshop.arranging.box import Box
from woodtorch.workshop.arranging.in_the_way import in_the_way
from woodtorch.workshop.arranging.spot import Spot
from woodtorch.workshop.at_rest.screws_at_rest import screws_at_rest
from woodtorch.workshop.at_rest.shelf_at_rest import shelf_at_rest
from woodtorch.workshop.at_rest.shelf_size import shelf_size
from woodtorch.workshop.at_rest.tool_at_rest import tool_at_rest
from woodtorch.workshop.at_rest.wood_at_rest import MOST_DRAWN, wood_at_rest
from woodtorch.workshop.shelf import SHELF
from woodtorch.workshop.things.screws_thing import screws_thing
from woodtorch.workshop.things.thing import Thing
from woodtorch.workshop.things.tool_thing import tool_thing
from woodtorch.workshop.things.wood_thing import wood_thing
from woodtorch.workshop.workshop_picture import workshop_picture

__all__ = [
    "MOST_DRAWN",
    "SHELF",
    "Box",
    "Spot",
    "Thing",
    "arrange",
    "in_the_way",
    "screws_at_rest",
    "screws_thing",
    "shelf_at_rest",
    "shelf_size",
    "tool_at_rest",
    "tool_thing",
    "wood_at_rest",
    "wood_thing",
    "workshop_picture",
]
