"""Builds the CAD models of WoodTorch's general tools.

Needs the "cad" extra. Run this after changing a model, then commit the STEP files
and the triangle files it writes beside them:

    python scripts/make_tool_models.py quick_clamp

Leave out the names to build every model.

Conventions: millimetres, the origin at the point that does the work, and +z
pointing away from the wood. See woodtorch/tools for each tool's details.
"""

import math
import sys
from datetime import datetime

from build123d import (
    Align, Axis, Box, Circle, Color, Compound, Cone, Cylinder, Plane, Polygon, Pos,
    RectangleRounded, RegularPolygon, Rot, SlotOverall, Sphere, export_step, extrude, fillet,
)

from woodtorch.cad import write_triangles
from woodtorch.tools import MODELS

STEEL, DARK, BLACK = (0.74, 0.77, 0.80), (0.28, 0.30, 0.33), (0.15, 0.16, 0.18)
BEECH, BRASS = (0.72, 0.42, 0.22), (0.85, 0.66, 0.25)
RED, YELLOW, BLUE, WHITE = (0.80, 0.18, 0.14), (0.98, 0.78, 0.12), (0.12, 0.38, 0.66), (0.96, 0.95, 0.9)
UP = (Align.CENTER, Align.CENTER, Align.MIN)


def box(x0, x1, y0, y1, z0, z1):
    middle = Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    return middle * Box(x1 - x0, y1 - y0, z1 - z0)


def rounded(shape, radius, axis=None):
    edges = shape.edges() if axis is None else shape.edges().filter_by(axis)
    return fillet(edges, radius)


def cylinder(radius, z0, z1, x=0, y=0):
    return Pos(x, y, z0) * Cylinder(radius, z1 - z0, align=UP)


def cone(r0, r1, z0, z1):
    return Pos(0, 0, z0) * Cone(r0, r1, z1 - z0, align=UP)


def beam(start, end, width, depth):
    """A bar of rectangular section between two points."""
    length = math.dist(start, end)
    along = Plane(origin=start, z_dir=[b - a for a, b in zip(start, end)], x_dir=(1, 0, 0))
    return along * Box(width, depth, length, align=UP)


def tenon_saw():
    teeth = [(-150 + 6 * i + dx, z) for i in range(50) for dx, z in ((0, 0), (5, 4))]
    outline = [(-150, 78), *teeth, (150, 0), (150, 78)]
    blade = extrude(Plane.XZ * Polygon(*outline, align=None), 0.45, both=True)
    back = rounded(box(-150, 152, -4, 4, 70, 84), 1.5)
    shape = Pos(-190, 0, 48) * (Plane.XZ * RectangleRounded(100, 116, 26))
    hole = Pos(-196, 0, 46) * (Plane.XZ * (Rot(0, 0, 78) * SlotOverall(76, 32)))
    handle = rounded(extrude(shape - hole, 11, both=True), 4)
    return {"blade": (blade, STEEL), "back": (back, BRASS), "handle": (handle, BEECH)}


def band_saw():
    """The teeth are at the origin and face the front. The fence is 100 mm to the left of them."""
    def across(radius, x, y0, y1, z):
        """A cylinder that runs front to back."""
        return Pos(x, (y0 + y1) / 2, z) * (Rot(90, 0, 0) * Cylinder(radius, y1 - y0))

    def panel(x0, x1, z0, z1, y0, y1, radius):
        return rounded(box(x0, x1, y0, y1, z0, z1), radius, Axis.Y)

    middle, upper, lower = -172, 395, -345  # The wheels, whose right-hand edges are at the blade.
    teeth = [(y, z) for i in range(54) for y, z in ((0, -130 + 6 * i), (4, -125 + 6 * i))]
    blade = extrude(Plane.YZ * Polygon((16, -130), *teeth, (16, 194), align=None), 0.4, both=True)
    housings = [panel(-420, 28, z - 200, z + 200, -45, 75, 85) for z in (upper, lower)]
    doors = [panel(-408, 16, z - 188, z + 188, -55, -45, 74) + across(150, middle, -61, -55, z) for z in (upper, lower)]
    knobs = [across(13, 2, -78, -55, z) for z in (upper, lower)]
    column = box(-420, -340, -35, 65, lower, upper)
    table = rounded(box(-320, 228, -200, 200, -30, 0), 6, Axis.Z)
    table -= box(100, 119, -201, 201, -10, 1)  # For a mitre gauge.
    table -= box(-1, 1, -201, 0, -31, 1)  # For changing the blade.
    table -= cylinder(28, -31, 1, 0, 8)
    insert = cylinder(28, -8, 0, 0, 8) - box(-3, 3, -2, 19, -9, 1)
    trunnions = [box(x - 14, x + 14, -70, 90, -146, -30) for x in (-70, 70)]
    post = box(-9, 9, 24, 42, 80, 260)
    guides = rounded(box(-24, 24, 18, 48, 70, 104), 4) + box(-20, -3, 2, 18, 74, 92) + box(3, 20, 2, 18, 74, 92)
    guard = box(-14, 14, -14, -8, 92, 196) + box(-14, -10, -8, 20, 92, 196)
    fence = rounded(box(-128, -100, -206, 205, 1, 62), 3, Axis.Y)
    slider = rounded(box(-150, -78, -240, -201, -34, 16), 5)
    lever = Pos(-114, -246, -52) * (Rot(-20, 0, 0) * rounded(Box(16, 10, 70), 3))
    tension = cylinder(8, 590, 622, middle, 15) + rounded(cylinder(30, 622, 640, middle, 15), 4)
    cabinet = extrude(Plane.XZ * Polygon((-400, -540), (8, -540), (40, -935), (-432, -935), align=None), 105, both=True)
    plate = rounded(box(-460, 70, -170, 190, -950, -935), 12, Axis.Z)
    motor = rounded(across(68, middle, 75, 250, lower), 8)
    switch = rounded(box(-408, -352, -52, -35, 40, 130), 4)
    return {
        "blade": (blade, STEEL),
        "column": (column, WHITE),
        "housings": (Compound(housings), WHITE),
        "doors": (Compound(doors), WHITE),
        "door knobs": (Compound(knobs), BLACK),
        "table": (table, STEEL),
        "table insert": (insert, DARK),
        "trunnions": (Compound(trunnions), DARK),
        "rail": (box(-335, 228, -224, -208, -28, -8), STEEL),
        # Everything that slides along the rail.
        "fence": (fence, STEEL),
        "fence slider": (slider, DARK),
        "fence lever": (lever, RED),
        "guide post": (post, STEEL),
        "guides": (guides, DARK),
        "guard": (guard, YELLOW),
        "tension knob": (tension, RED),
        "stand": (Pos(0, 10, 0) * cabinet + plate, DARK),
        "motor": (motor, DARK),
        "switch": (switch, BLACK),
        "start button": (across(10, -380, -58, -52, 106), (0.20, 0.60, 0.30)),
        "stop button": (across(13, -380, -62, -52, 68), RED),
    }


def tape_measure():
    case = rounded(rounded(box(0, 72, -17, 17, 0, 66), 14, Axis.Y), 2)
    badge = Pos(38, 0, 33) * (Rot(90, 0, 0) * Cylinder(22, 36))
    lock = rounded(box(14, 34, -6, 6, 64, 71), 2)
    return {"case": (case, YELLOW), "badge": (badge, BLACK), "lock": (lock, RED)}


def pencil():
    body = Pos(0, 0, 24) * extrude(RegularPolygon(4.2, 6), 122)
    return {
        "lead": (cone(0.2, 1.3, 0, 6), BLACK),
        "wood": (cone(1.3, 3.9, 6, 24), (0.93, 0.78, 0.55)),
        "body": (body, RED),
        "ferrule": (cylinder(4.2, 146, 158), STEEL),
        "eraser": (cylinder(3.9, 158, 168), (0.92, 0.55, 0.55)),
    }


def try_square():
    blade = box(-38, 0, 0, 230, 0, 1.6)
    stock = rounded(box(-120, 0, -20, 0, -15, 8), 2)
    face = box(-120, 0, -0.1, 1.2, -15, 0)
    return {"blade": (blade, STEEL), "stock": (stock, BEECH), "face": (face, BRASS)}


def ruler():
    return {"blade": (box(-150, 150, -30, 0, 0, 1.2), STEEL)}


def drill():
    body = rounded(cylinder(27, 86, 205), 7)
    grip = rounded(box(-140, -12, -17, 17, 132, 172), 9)
    battery = rounded(box(-182, -136, -34, 34, 106, 200), 6)
    trigger = rounded(box(-62, -38, -8, 8, 121, 137), 3)
    chuck = cone(9, 19, 46, 70) + cylinder(19, 70, 86)
    return {
        "bit": (cone(0.2, 1.5, 0, 3) + cylinder(1.5, 3, 46), STEEL),
        "chuck": (chuck, DARK),
        "body": (body, BLUE),
        "grip": (grip, BLACK),
        "battery": (battery, DARK),
        "trigger": (trigger, RED),
    }


def screwdriver():
    handle = cylinder(15, 108, 205) + Pos(0, 0, 205) * Sphere(15)
    for i in range(6):
        angle = math.radians(60 * i)
        handle -= cylinder(4, 125, 230, 17 * math.cos(angle), 17 * math.sin(angle))
    return {
        "shaft": (cone(1, 3, 0, 6) + cylinder(3, 6, 108), STEEL),
        "collar": (cylinder(9, 104, 112), BLACK),
        "handle": (handle, RED),
    }


def glue_bottle():
    body = rounded(cylinder(30, 58, 190), 9)
    return {
        "nozzle": (cone(1.5, 9, 0, 40), RED),
        "cap": (cylinder(15, 40, 58), RED),
        "bottle": (body, WHITE),
        "label": (cylinder(30.4, 95, 155), BLUE),
    }


def clamp():
    bar = box(-102, -86, -4, 4, -45, 190)
    lower = rounded(box(-106, 12, -9, 9, -30, -8), 4, Axis.Y)
    lower_pad = cylinder(13, -8, 0)
    upper = rounded(box(-108, 14, -10, 10, 74, 98), 4, Axis.Y)
    spindle = cylinder(5, 58, 120)
    upper_pad = cylinder(13, 50, 58)
    handle = rounded(cylinder(13, 120, 205), 4)
    # The moving jaw is one part, so that it slides as a whole.
    return {
        "bar": (bar, STEEL),
        "lower jaw": (lower + lower_pad, DARK),
        "upper jaw": (upper + spindle + upper_pad, DARK),
        "upper jaw handle": (handle, RED),
    }


def quick_clamp():
    """Opens to 300 mm. ``QuickClamp`` stretches the bar for other sizes."""
    def side_view(*points, thick):
        return extrude(Plane.XZ * Polygon(*points, align=None), thick / 2, both=True)

    lower = rounded(side_view((-108, -38), (-108, -4), (-76, -6), (14, -8), (14, -20), (-66, -38), thick=20), 3)
    arm = rounded(side_view((-108, 54), (-108, 122), (-76, 122), (-58, 96), (14, 74), (14, 58), (-76, 54), thick=20), 3)
    head = rounded(box(-110, -74, -13, 13, 60, 118), 4)
    grip = rounded(side_view((-104, 116), (-104, 92), (-150, 90), (-194, 80), (-200, 92), (-192, 106), (-150, 116), thick=22), 5)
    trigger = rounded(side_view((-104, 82), (-104, 66), (-140, 62), (-178, 54), (-182, 62), (-142, 76), thick=14), 4, Axis.Y)
    lever = rounded(box(-98, -80, -7, 7, 116, 128), 2)
    pad = rounded(box(-15, 15, -12, 12, -9, 0), 2, Axis.Z)
    return {
        "bar": (box(-100, -80, -3, 3, -14, 400), STEEL),
        "lower jaw": (lower, DARK),
        "lower pad": (pad, BLACK),
        # Everything that slides along the bar.
        "upper jaw": (arm + head, DARK),
        "upper jaw grip": (grip, DARK),
        "upper jaw trigger": (trigger, RED),
        "upper jaw lever": (lever, RED),
        "upper jaw pad": (Pos(0, 0, 59) * pad, BLACK),
    }


def folding_workbench():
    holes = [(x, y) for x in range(-240, 241, 80) for y in (35, 90)]

    def jaw(side):
        shape = rounded(box(-305, 305, *sorted((5 * side, 120 * side)), -25, 0), 3, Axis.Z)
        for x, y in holes:
            shape -= cylinder(9, -30, 5, x, side * y)
        return shape

    pegs = [
        cylinder(9, -20, 0, x, 11) + rounded(box(x - 14, x + 14, 0, 24, 0, 14), 3, Axis.Z)
        for x in (-200, 200)
    ]
    legs, feet = [], []
    for x in (-235, 235):
        for side in (-1, 1):
            legs.append(beam((x, 45 * side, -60), (x, 270 * side, -765), 32, 32))
            feet.append(box(x - 24, x + 24, 270 * side - 30, 270 * side + 30, -780, -760))
    for side in (-1, 1):
        legs.append(box(-235, 235, 196 * side - 12, 196 * side + 12, -545, -515))
    beams = [box(x - 20, x + 20, -115, 115, -62, -25) for x in (-235, 235)]
    screws = [Pos(x, -140, -45) * (Rot(90, 0, 0) * Cylinder(6, 60)) for x in (-235, 235)]
    knobs = [Pos(x, -172, -45) * (Rot(90, 0, 0) * Cylinder(24, 14)) for x in (-235, 235)]
    flip = Rot(0, 0, 180)
    return {
        "back jaw": (jaw(1), (0.80, 0.62, 0.40)),
        "front jaw": (jaw(-1), (0.80, 0.62, 0.40)),
        "back pegs": (Compound(pegs), RED),
        "front pegs": (Compound([flip * p for p in pegs]), RED),
        "legs": (Compound(legs), DARK),
        "beams": (Compound(beams + screws), STEEL),
        "feet": (Compound(feet), BLACK),
        "handles": (Compound(knobs), RED),
    }


def table():
    top = rounded(box(-700, 700, -350, 350, -30, 0), 6, Axis.Z)
    legs = [
        box(x - 32, x + 32, y - 32, y + 32, -740, -30) for x in (-630, 630) for y in (-280, 280)
    ]
    rails = [box(-630, 630, y - 10, y + 10, -110, -30) for y in (-280, 280)]
    rails += [box(x - 10, x + 10, -280, 280, -110, -30) for x in (-630, 630)]
    return {
        "top": (top, (0.70, 0.55, 0.40)),
        "legs": (Compound(legs), (0.60, 0.46, 0.33)),
        "rails": (Compound(rails), (0.60, 0.46, 0.33)),
    }


def mitre_saw():
    """The wood lies along x, in front of the fence. The blade crosses it at the origin."""
    bed = rounded(box(-260, 260, -130, 45, -45, -8), 5) + box(-260, 260, -130, 45, -8, 0)
    turntable = cylinder(95, -48, 0.4, 0, -40)
    fence = box(-250, -45, 0, 14, 0, 48) + box(45, 250, 0, 14, 0, 48)
    blade = box(-0.5, 0.5, -330, 230, 9, 42)
    frame = rounded(box(-7, 7, -330, 230, 92, 108), 4) + box(-5, 5, -330, -318, 20, 95) + box(-5, 5, 218, 230, 20, 95)
    posts = cylinder(6, 0, 150, 0, 150) + cylinder(6, 0, 150, 0, -160)
    handle = rounded(box(-13, 13, -440, -330, 40, 130), 9) - rounded(box(-20, 20, -415, -352, 62, 108), 9)
    return {
        "bed": (bed, DARK), "turntable": (turntable, STEEL), "fence": (fence, STEEL), "arm blade": (blade, STEEL),
        "arm frame": (frame, BLUE), "arm posts": (posts, STEEL), "arm handle": (handle, BLACK),
    }


def chisel():
    blade = extrude(Plane.YZ * Polygon((0, 0), (0, 130), (4, 130), (4, 12), align=None), 9, both=True)
    handle = rounded(Pos(0, 2, 145) * Cylinder(14, 120, align=UP), 6)
    return {"blade": (blade, STEEL), "neck": (cylinder(5, 128, 146, 0, 2), STEEL), "handle": (handle, YELLOW)}


def hammer():
    head = cylinder(13, 0, 30) + cylinder(9, 30, 62) + box(-9, 9, -6, 6, 62, 112)
    handle = rounded(box(-285, 0, -10, 10, 38, 56), 7)
    return {"head": (head, STEEL), "handle": (handle, BEECH)}


def drill_bits():
    case = rounded(box(-70, 70, -18, 18, 0, 34), 4)
    bits = [cylinder(0.8 + 0.6 * i, 34, 78 + 5 * i, -56 + 16 * i) for i in range(7)]
    sink = Pos(56, 0, 76) * Cone(3, 9, 10, align=UP) + cylinder(3, 34, 76, 56)
    return {"case": (case, RED), **{f"bit {i}": (bit, STEEL) for i, bit in enumerate(bits)}, "countersink": (sink, DARK)}


ALL = (
    tenon_saw, band_saw, tape_measure, pencil, try_square, ruler, drill, screwdriver, glue_bottle, clamp,
    quick_clamp, folding_workbench, table, mitre_saw, chisel, hammer, drill_bits,
)


def main(names):
    MODELS.mkdir(exist_ok=True)
    unknown = set(names) - {make.__name__ for make in ALL}
    if unknown:
        raise SystemExit(f"There is no model called {', '.join(sorted(unknown))}")
    for make in ALL:
        if names and make.__name__ not in names:
            continue
        parts = []
        for label, (shape, colour) in make().items():
            part = Compound(shape.solids()) if len(shape.solids()) > 1 else shape.solid()
            part.label, part.color = label, Color(*colour)
            parts.append(part)
        path = MODELS / f"{make.__name__}.step"
        # A fixed date keeps the file the same if the model hasn't changed.
        export_step(
            Compound(label=make.__name__, children=parts), path, timestamp=datetime(2026, 1, 1)
        )
        write_triangles(path)
        print(f"{path.name}: {len(parts)} parts, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
