"""Draws 3D scenes as pencil sketches, called "Andy's Pencil".

Only wood is coloured in. Tools are plain pencil drawings, shadows are hatched, and
red always means "do this now". Lines wobble slightly but never leave their edge, so
the pictures stay accurate.

Shapes are filled in with a depth buffer, so any mix of boards and CAD models hides
correctly. Text and measurements go on top as SVG, so that they stay sharp.
"""

from __future__ import annotations

import base64
import ctypes
import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape

import torch
from torch import Tensor

from woodtorch.mesh import Mesh, vector

TOWARDS_VIEWER = (-0.7, -1.0, 0.85)  # From the front, a little to the left and above.
PAPER = (0.980, 0.965, 0.925)  # The same as --paper in booklet.css.
WHITE = (1.0, 0.992, 0.973)
INK, RED = "#33302e", "#d3301f"
RED_PENCIL = (0.83, 0.19, 0.12)  # The same red, for lines drawn on the wood.
_GRAPHITE, _HATCHING = (0.20, 0.19, 0.18), (0.42, 0.38, 0.36)
_LIGHT = (-0.75, -0.3, 0.8)  # A low sun, from the left.


@dataclass(frozen=True, eq=False)
class Item:
    """Something in a scene. A ``label`` is drawn on the part of it that shows.

    ``look`` is how it is coloured in: "paper" is left almost white, "wood" has its
    own colours and a grain, and "colour" has flat colours. A "wood" mesh must come
    from ``hexahedron``, which is how the grain knows which way the board runs.
    """

    mesh: Mesh
    label: str = ""
    outline: bool = True
    look: str = "paper"

    def __post_init__(self) -> None:
        if self.look not in ("paper", "wood", "colour"):
            raise ValueError(f'look must be "paper", "wood" or "colour", not {self.look!r}.')


class Camera:
    """A view with no perspective, framed to fit some points."""

    def __init__(
        self,
        focus: Tensor,
        width: int,
        height: int,
        *,
        margin: float = 30,
        smallest: float = 150,
        towards: Sequence[float] = TOWARDS_VIEWER,
    ) -> None:
        self.width, self.height = width, height
        self.towards = vector(*towards) / vector(*towards).norm()
        up = vector(0, 0, 1) - self.towards[2] * self.towards
        self.up = up / up.norm()
        self.right = torch.linalg.cross(self.up, self.towards)
        flat = torch.stack((focus @ self.right, focus @ self.up), -1)
        low, high = flat.amin(0), flat.amax(0)
        size = (high - low).clamp(min=smallest)
        self.scale = min(
            (width - 2 * margin) / size[0].item(), (height - 2 * margin) / size[1].item()
        )
        self._middle = (low + high) / 2

    def flatten(self, points: Tensor) -> Tensor:
        """Page positions, with y downwards."""
        x = (points @ self.right - self._middle[0]) * self.scale + self.width / 2
        y = self.height / 2 - (points @ self.up - self._middle[1]) * self.scale
        return torch.stack((x, y), -1)

    def spot(self, point: Tensor) -> tuple[float, float]:
        x, y = self.flatten(point).tolist()
        return x, y

    def rays(self, x: Tensor, y: Tensor) -> Tensor:
        """A point in space behind each page position, level with the origin."""
        across = (x - self.width / 2) / self.scale + self._middle[0]
        up = (self.height / 2 - y) / self.scale + self._middle[1]
        return across[..., None] * self.right + up[..., None] * self.up


def _rasterise(camera: Camera, triangles: Tensor, zoom: int) -> Tensor:
    """The index of the nearest triangle at each pixel, or -1."""
    width, height = camera.width * zoom, camera.height * zoom
    flat = camera.flatten(triangles) * zoom
    depth = triangles @ camera.towards
    x, y = flat[..., 0], flat[..., 1]

    # Depth across a triangle is d0 + a (x - x0) + b (y - y0).
    ax, ay = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]
    bx, by = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0]
    ad, bd = depth[:, 1] - depth[:, 0], depth[:, 2] - depth[:, 0]
    area = ax * by - bx * ay
    flat_on = area.abs() > 1e-9
    safe = torch.where(flat_on, area, torch.ones_like(area))
    slope_x, slope_y = (ad * by - bd * ay) / safe, (bd * ax - ad * bx) / safe

    # Split triangles into rows, and rows into pixels.
    first = torch.ceil(y.amin(1) - 0.5).clamp(0, height).long()
    last = torch.ceil(y.amax(1) - 0.5).clamp(0, height).long()
    rows = torch.where(flat_on, last - first, torch.zeros_like(first))
    owner = torch.arange(len(triangles)).repeat_interleave(rows)
    starts = torch.cumsum(rows, 0) - rows
    row = first[owner] + torch.arange(len(owner)) - starts[owner]
    centre = row + 0.5
    left = torch.full_like(centre, math.inf)
    right = torch.full_like(centre, -math.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        yi, yj, xi, xj = y[owner, i], y[owner, j], x[owner, i], x[owner, j]
        crosses = (yi <= centre) != (yj <= centre)
        gap = torch.where(crosses, yj - yi, torch.ones_like(yi))
        at = xi + (centre - yi) / gap * (xj - xi)
        left = torch.where(crosses, torch.minimum(left, at), left)
        right = torch.where(crosses, torch.maximum(right, at), right)
    hit = left <= right
    owner, row, left, right = owner[hit], row[hit], left[hit], right[hit]
    begin = torch.ceil(left - 0.5).clamp(0, width).long()
    count = torch.ceil(right - 0.5).clamp(0, width).long() - begin
    piece = torch.arange(len(owner)).repeat_interleave(count)
    starts = torch.cumsum(count, 0) - count
    column = begin[piece] + torch.arange(len(piece)) - starts[piece]
    owner, row = owner[piece], row[piece]
    pixel = row * width + column
    near = (
        depth[owner, 0]
        + slope_x[owner] * (column + 0.5 - x[owner, 0])
        + slope_y[owner] * (row + 0.5 - y[owner, 0])
    )
    nearest = torch.full((width * height,), -math.inf, dtype=torch.float64)
    nearest.scatter_reduce_(0, pixel, near, "amax")
    front = near >= nearest[pixel] - 1e-7
    winner = torch.full((width * height,), -1, dtype=torch.long)
    winner.scatter_reduce_(0, pixel[front], owner[front], "amax")
    return winner.view(height, width)


def _thicken(mask: Tensor, size: int) -> Tensor:
    """Grow the marked pixels into a square of this size."""
    for axis in (0, 1):
        grown, length = mask.clone(), mask.shape[axis]
        for step in range(1, size // 2 + 1):
            grown.narrow(axis, step, length - step).logical_or_(mask.narrow(axis, 0, length - step))
            grown.narrow(axis, 0, length - step).logical_or_(mask.narrow(axis, step, length - step))
        mask = grown
    return mask


def _png(pixels: Tensor) -> bytes:
    """An image with up to 256 colours, which keeps pencil texture small to store."""
    height, width, _ = pixels.shape
    coarse = ((pixels.reshape(-1, 3).long() + 4) // 8 * 8).clamp(max=255)
    keys = coarse[:, 0] << 16 | coarse[:, 1] << 8 | coarse[:, 2]
    found, index, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    colours = torch.stack((found >> 16, found >> 8 & 255, found & 255), -1)
    common = colours[counts.argsort(descending=True, stable=True)[:256]]
    nearest = torch.cdist(colours.float(), common.float()).argmin(1)
    # The true average of each group, so that rounding doesn't shift the colours.
    index = nearest[index]
    totals = torch.zeros(len(common), 3, dtype=torch.long)
    totals.index_add_(0, index, pixels.reshape(-1, 3).long())
    sizes = torch.bincount(index, minlength=len(common)).clamp(min=1)
    palette = (totals / sizes[:, None]).round().to(torch.uint8)

    rows = index.to(torch.uint8).view(height, width)
    rows = torch.cat((torch.zeros(height, 1, dtype=torch.uint8), rows), 1).contiguous()
    raw = ctypes.string_at(rows.data_ptr(), rows.numel())

    def chunk(kind: bytes, data: bytes) -> bytes:
        check = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", check)

    header = struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"PLTE", bytes(palette.flatten().tolist()))
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    )


@lru_cache(maxsize=64)
def _noise(height: int, width: int, size: float, seed: int = 0) -> Tensor:
    """Smooth random values, mostly from -1 to 1, with blobs about ``size`` pixels wide.

    The same picture always gets the same noise. Don't change the result in place.
    """
    random = torch.Generator().manual_seed(seed)
    coarse = torch.randn(1, 1, int(height / size) + 3, int(width / size) + 3, generator=random)
    smooth = torch.nn.functional.interpolate(
        coarse, size=(height, width), mode="bilinear", align_corners=False
    )[0, 0]
    return smooth / smooth.std() / 1.5


@lru_cache(maxsize=16)
def _hatching(height: int, width: int, spacing: float, angle: float) -> Tensor:
    """Slightly uneven diagonal strokes: 1 on a stroke and 0 between them."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    across = x * math.cos(angle) + y * math.sin(angle) + _noise(height, width, spacing * 12, 1)
    strokes = (torch.sin(across * 2 * math.pi / spacing) * 1.6 + 0.2).clamp(0, 1)
    return strokes * (0.85 + 0.25 * _noise(height, width, 3, 2)).clamp(0, 1)


@lru_cache(maxsize=16)
def _wobble(height: int, width: int, zoom: int, seed: int) -> Tensor:
    """For each pixel, the index of a neighbour up to about half a page unit away."""
    shifts = [
        (_noise(height, width, 38 * zoom, seed + i) * 0.5 * zoom).round().long() for i in (0, 1)
    ]
    y = (torch.arange(height)[:, None] + shifts[0]).clamp(0, height - 1)
    x = (torch.arange(width)[None] + shifts[1]).clamp(0, width - 1)
    return y * width + x


def _grain(mesh: Mesh, points: Tensor) -> Tensor:
    """How dark the wood grain is at some points on a board, from 0 to 1."""
    corner, start, end = mesh.triangles[0, 0], mesh.triangles[4, 1], mesh.triangles[4, 2]
    along = torch.nn.functional.normalize(start - corner, dim=0)
    up = torch.nn.functional.normalize(end - start, dim=0)
    axes = torch.stack((along, torch.linalg.cross(up, along), up), -1)
    size = (mesh.points - corner) @ axes
    x, y, z = ((points - corner) @ axes).unbind(-1)
    # Boards of different sizes come from different parts of the tree.
    seed = (size[:, 0].amax() * 0.013 + size[:, 1].amax() * 0.07).item()
    middle = size[:, 1].amax() * (0.5 + 0.3 * math.sin(seed))
    bend = 9 * torch.sin(x / 170 + seed) + 4 * torch.sin(x / 61 + 2 * seed)
    rings = torch.hypot(y - middle - bend, z + 28)
    lines = (0.5 + 0.5 * torch.sin(rings * 0.42 + 1.2 * torch.sin(x / 240 + seed))) ** 9
    # Lines fade in and out along the board, like light pencil strokes.
    fade = 0.6 + 0.4 * torch.sin(x / 95 + rings * 0.13 + seed)
    # Where a ring lies level with the surface it would be a wide smudge, so leave it out.
    steep = ((y - middle - bend).abs() / rings * 2.2).clamp(max=1) ** 2
    return lines * fade * torch.where((z - size[:, 2].amax()).abs() < 0.5, steep, 1.0)


def _shadows(triangles: Tensor, normals: Tensor, points: Tensor) -> Tensor:
    """Which points are hidden from the light by something else."""
    if not len(points):
        return torch.zeros(0, dtype=torch.bool)
    size = 400
    # Only look at what is in the picture, so that close-ups get detailed shadows.
    sun = Camera(points, size, size, margin=4, towards=_LIGHT)
    lit = _rasterise(sun, triangles, 1)
    x, y = sun.flatten(points).long().clamp(0, size - 1).unbind(-1)
    blocker = lit[y, x]
    normal = normals[blocker]
    slope = normal @ sun.towards
    # Skip surfaces that are edge on to the light, where the distance is unreliable.
    clear = (blocker < 0) | (slope.abs() < 0.05)
    slope = torch.where(clear, torch.ones_like(slope), slope)
    gap = ((triangles[blocker, 0] - points) * normal).sum(-1) / slope
    return ~clear & (gap > 5)


@torch.no_grad()
def paint(
    items: Sequence[Item],
    camera: Camera,
    *,
    background: Sequence[float] = PAPER,
    detail: int = 2,
    floor: float | None = None,
) -> tuple[bytes, dict[str, tuple[float, float]]]:
    """Return a PNG, and where to write each label so that it sits on its item.

    The PNG has ``detail`` pixels per page unit. Lines are drawn at twice that first
    to smooth them. ``floor`` is the height of a level surface to cast shadows on.
    """
    zoom = detail * 2
    triangles = torch.cat([i.mesh.triangles for i in items])
    owners, bodies, faces, colours = [], [], [], []
    body_count = face_count = 0
    for index, item in enumerate(items):
        owners.append(torch.full_like(item.mesh.faces, index))
        bodies.append(item.mesh.bodies + body_count)
        faces.append(item.mesh.faces + face_count)
        body_count += int(item.mesh.bodies.max()) + 1
        face_count += int(item.mesh.faces.max()) + 1
        colour = item.mesh.colours
        if item.look == "paper":
            # Dark parts get a little tone, so that tools are easy to recognise.
            colour = vector(*WHITE) * (0.78 + 0.22 * colour.mean(-1, keepdim=True))
        colours.append(colour)
    empty = torch.tensor([-1])
    owners, bodies, faces = (torch.cat((*ids, empty)) for ids in (owners, bodies, faces))
    colours = torch.cat((*colours, vector(*background)[None])).float()

    normals = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = torch.nn.functional.normalize(normals, dim=-1)
    normals = normals * torch.where(normals @ camera.towards < 0, -1.0, 1.0)[:, None]
    normals = torch.cat((normals, vector(0, 0, 1)[None]))
    light = vector(*_LIGHT) / vector(*_LIGHT).norm()

    winner = _rasterise(camera, triangles, zoom)
    height, width = winner.shape

    def shrink(values: Tensor) -> Tensor:
        """Average each 2 by 2 square, from drawing size to finished size."""
        return torch.nn.functional.avg_pool2d(values.movedim(-1, 0)[None], 2)[0].movedim(0, -1)

    picture = shrink(colours[winner])
    owner, body, face = owners[winner], bodies[winner], faces[winner]

    # Colouring in is done at the finished size. Only lines need the extra detail.
    seen = winner[::2, ::2]
    rows, columns = (seen >= 0 if floor is None else seen >= -1).nonzero(as_tuple=True)
    which = seen[rows, columns]
    start = camera.rays((columns * 2 + 0.5) / zoom, (rows * 2 + 0.5) / zoom)
    corners = torch.cat((triangles[:, 0], vector(0, 0, floor or 0.0)[None]))
    normal = normals[which]
    facing = (normal @ camera.towards).clamp(min=1e-6)
    distance = ((corners[which] - start) * normal).sum(-1) / facing
    points = start + distance[:, None] * camera.towards
    dark = 0.55 * (1 - (normal @ light).clamp(min=0))
    dark = (dark + 0.75 * _shadows(triangles, normals, points)).clamp(max=1)
    shade = torch.zeros(seen.shape)
    shade[rows, columns] = dark.float()
    single = _hatching(*seen.shape, 2.75 * detail, 0.9) * (shade - 0.3).clamp(min=0) * 0.6
    double = _hatching(*seen.shape, 2.75 * detail, 2.3) * (shade - 0.72).clamp(min=0)

    grain = torch.zeros(seen.shape)
    wood = torch.zeros(seen.shape, dtype=torch.bool)
    for index, item in enumerate(items):
        if item.look == "wood":
            here = owners[which] == index
            wood[rows[here], columns[here]] = True
            grain[rows[here], columns[here]] = _grain(item.mesh, points[here]).float()
    # Coloured pencil skips over the roughness of the paper.
    tooth = 1 - (0.17 + 0.13 * _noise(*seen.shape, 1.6, 3)).clamp(0, 1)

    white, graphite, hatching = (torch.tensor(c) for c in (WHITE, _GRAPHITE, _HATCHING))
    grained = picture * (1 - grain[..., None] * torch.tensor((0.26, 0.32, 0.38)))
    picture = torch.where(
        wood[..., None], white + (grained - white) * tooth[..., None], picture
    )
    for strokes in (single, double):
        picture = picture + (hatching - picture) * strokes[..., None]

    thin = torch.zeros_like(owner, dtype=torch.bool)
    thick = torch.zeros_like(thin)
    normals = normals.float()
    outlined = torch.tensor([item.outline for item in items] + [True])
    for axis in (0, 1):
        last = owner.shape[axis] - 1
        here, there = (
            lambda t, a=axis: t.narrow(a, 0, last),
            lambda t, a=axis: t.narrow(a, 1, last),
        )
        inked = outlined[here(owner)] & outlined[there(owner)]
        here(thin).logical_or_((here(body) != there(body)) & inked)
        # Only pixels where the face changes can be on a crease.
        spots = (here(face) != there(face)).nonzero(as_tuple=True)
        bend = (normals[here(winner)[spots]] * normals[there(winner)[spots]]).sum(-1) < 0.9
        here(thin)[spots] |= bend & inked[spots]
        here(thick).logical_or_((here(owner) != there(owner)) & inked)
    lines = _thicken(thin, zoom // 2) | _thicken(thick, zoom // 2 + 2)
    for index, item in enumerate(items):
        if not item.outline:
            lines &= owner != index
    # Go over every line twice, as people do. The first pass is exactly on the edge.
    second = lines.flatten()[_wobble(height, width, zoom, 5)]
    strength = 0.62 * lines + 0.5 * second * (1 - 0.62 * lines.float())
    pressure = (0.92 + 0.16 * _noise(*seen.shape, 2.5, 4)).clamp(0, 1)
    picture = picture + (graphite - picture) * shrink(strength[..., None]) * pressure[..., None]
    png = _png((picture.clamp(0, 1) * 255).round().to(torch.uint8))

    spots = {}
    for index, item in enumerate(items):
        if item.label:
            seen = (owner == index).nonzero().double()
            if len(seen):
                middle = ((seen - seen.mean(0)) ** 2).sum(-1).argmin()
                spots[item.label] = (seen[middle, 1].item() / zoom, seen[middle, 0].item() / zoom)
    return png, spots


# Notes drawn on top of a picture. Each returns SVG for a given camera.


def _write(x: float, y: float, text: str, size: float = 21) -> str:
    """Lettering on a patch of paper, so that no line can be mistaken for a digit."""
    width = _text_width(text, size) + 6
    return (
        f'<rect x="{x - width / 2:.1f}" y="{y - size * 0.45:.1f}" width="{width:.1f}" '
        f'height="{size * 0.9:.1f}" rx="6" fill="#fffdf8"/>'
        f'<text x="{x:.1f}" y="{y + size * 0.3:.1f}" font-size="{size}" text-anchor="middle" '
        f'fill="{INK}">{escape(text)}</text>'
    )


def _text_width(text: str, size: float = 21) -> float:
    """How wide some lettering is. Every letter is the same width."""
    return len(text) * size * 0.4


def _head(x: float, y: float, dx: float, dy: float, size: float, colour: str) -> str:
    length = math.hypot(dx, dy) or 1
    dx, dy = dx / length * size, dy / length * size
    points = f"{x:.1f},{y:.1f} {x - dx - dy / 2:.1f},{y - dy + dx / 2:.1f} {x - dx + dy / 2:.1f},{y - dy - dx / 2:.1f}"
    return f'<polygon points="{points}" fill="{colour}"/>'


@dataclass(frozen=True, eq=False)
class Measure:
    """A measurement between two points, drawn to one side of them.

    ``avoid`` has the places of numbered marks, which mustn't hide the text.
    """

    start: Tensor
    end: Tensor
    side: Tensor
    text: str
    gap: float = 20
    avoid: Sequence[Tensor] = ()

    def points(self) -> list[Tensor]:
        return [self.start, self.end]

    def draw(self, camera: Camera) -> str:
        (x0, y0), (x1, y1) = camera.spot(self.start), camera.spot(self.end)
        (sx, sy), (ox, oy) = camera.spot(self.start + self.side), camera.spot(self.start)
        away = math.hypot(sx - ox, sy - oy) or 1
        gx, gy = (sx - ox) / away * self.gap, (sy - oy) / away * self.gap
        ax, ay, bx, by = x0 + gx, y0 + gy, x1 + gx, y1 + gy
        size = math.hypot(bx - ax, by - ay)
        lines = "".join(
            f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{RED}" '
            f'stroke-width="{w}"/>'
            for a, b, c, d, w in (
                (x0, y0, x0 + gx * 1.25, y0 + gy * 1.25, 1),
                (x1, y1, x1 + gx * 1.25, y1 + gy * 1.25, 1),
                (ax, ay, bx, by, 1.8),
            )
        )
        if size > 24:
            lines += _head(ax, ay, ax - bx, ay - by, 8, RED) + _head(bx, by, bx - ax, by - ay, 8, RED)
        # Short measurements have their text beside the line instead of on it.
        shift = 0 if size > _text_width(self.text) + 30 else 1
        # Otherwise it goes off centre, because letters are usually in the middle.
        along = 0.5 if shift else 0.3
        tx = ax + (bx - ax) * along + gx * 0.8 * shift
        ty = ay + (by - ay) * along + gy * 0.8 * shift
        half = _text_width(self.text) / 2 + 6
        marks = [camera.spot(point) for point in self.avoid]
        # A mark's number is above its cross.
        if shift and any(abs(tx - x) < half + 10 and -40 < ty - y < 18 for x, y in marks):
            # Go past the end of the line instead.
            dx, dy = (bx - ax) / (size or 1), (by - ay) / (size or 1)
            tx, ty = bx + dx * (half + 6), by + dy * (half + 6)
        tx = min(max(tx, half), camera.width - half)
        return lines + _write(tx, min(max(ty, 12), camera.height - 12), self.text)


@dataclass(frozen=True, eq=False)
class Arrow:
    """A fat arrow showing which way something moves."""

    start: Tensor
    end: Tensor

    def points(self) -> list[Tensor]:
        return [self.start, self.end]

    def draw(self, camera: Camera) -> str:
        (x0, y0), (x1, y1) = camera.spot(self.start), camera.spot(self.end)
        length = math.hypot(x1 - x0, y1 - y0) or 1
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        head = min(16.0, length * 0.6)
        outline = [
            (along * dx - across * dy + x0, along * dy + across * dx + y0)
            for along, across in (
                (0, 4), (length - head, 4), (length - head, 10), (length, 0),
                (length - head, -10), (length - head, -4), (0, -4),
            )
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in outline)
        return f'<polygon points="{path}" fill="{RED}" stroke="#fff" stroke-width="1.5"/>'


@dataclass(frozen=True, eq=False)
class Turn:
    """A curved arrow for turning something clockwise, seen from above."""

    centre: Tensor
    radius: float

    def points(self) -> list[Tensor]:
        return [self.centre]

    def draw(self, camera: Camera) -> str:
        angles = [math.radians(200 - 250 * i / 24) for i in range(25)]
        ring = [
            camera.spot(self.centre + self.radius * vector(math.cos(a), math.sin(a), 0))
            for a in angles
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in ring)
        (x0, y0), (x1, y1) = ring[-3], ring[-1]
        ends = (x1 + (x1 - x0) * 0.6, y1 + (y1 - y0) * 0.6, x1 - x0, y1 - y0)
        return "".join(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{width}"/>'
            for colour, width in (("#fff", 7), (RED, 4))
        ) + _head(*ends, 14, RED)


@dataclass(frozen=True, eq=False)
class Mark:
    """A pencilled cross, with an optional number."""

    point: Tensor
    text: str = ""

    def points(self) -> list[Tensor]:
        return [self.point]

    def draw(self, camera: Camera) -> str:
        x, y = camera.spot(self.point)
        cross = "".join(
            f'<path d="M{x - 5:.1f} {y - 5:.1f}l10 10m0 -10l-10 10" stroke="{c}" stroke-width="{w}"/>'
            for c, w in (("#fff", 5), (RED, 2.5))
        )
        if not self.text:
            return cross
        # In a red dot, so that it can't be read as part of a measurement beside it.
        return cross + (
            f'<circle cx="{x:.1f}" cy="{y - 17:.1f}" r="8.5" fill="{RED}" stroke="#fffdf8" '
            f'stroke-width="1.5"/><text x="{x:.1f}" y="{y - 11.5:.1f}" font-size="17" '
            f'text-anchor="middle" fill="#fff">{escape(self.text)}</text>'
        )


Note = Measure | Arrow | Turn | Mark


def _spread_out(spots: dict[str, tuple[float, float]], apart: float = 25) -> None:
    """Nudge labels away from each other until none overlap."""
    names = list(spots)
    for _ in range(12):
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                (ax, ay), (bx, by) = spots[a], spots[b]
                dx, dy = (bx - ax, by - ay) if (ax, ay) != (bx, by) else (1.0, 0.0)
                gap = math.hypot(dx, dy)
                if gap < apart:
                    push = (apart - gap) / 2 / gap
                    spots[a] = ax - dx * push, ay - dy * push
                    spots[b] = bx + dx * push, by + dy * push


@dataclass(frozen=True, eq=False)
class Scene:
    """Items and notes, framed around ``focus`` or, if it is empty, everything."""

    items: Sequence[Item]
    notes: Sequence[Note] = ()
    focus: Sequence[Tensor] = field(default_factory=tuple)
    floor: float | None = None  # The height of a surface to cast shadows on.

    def svg(
        self, width: int, height: int, title: str, *, margin: float = 34,
        background: Sequence[float] = PAPER, smallest: float = 150,
    ) -> str:
        points = [p.reshape(-1, 3) for p in self.focus] or [i.mesh.points for i in self.items]
        points += [p.reshape(-1, 3) for note in self.notes for p in note.points()]
        camera = Camera(
            torch.cat(points).detach().double(), width, height, margin=margin, smallest=smallest
        )
        png, spots = paint(self.items, camera, background=background, floor=self.floor)
        _spread_out(spots)
        labels = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{8 + 2.5 * len(label):.1f}" fill="#fffdf8" '
            f'stroke="{INK}" stroke-width="1.2"/><text x="{x:.1f}" y="{y + 6:.1f}" '
            f'font-size="20" text-anchor="middle" fill="{INK}">{escape(label)}</text>'
            for label, (x, y) in ((k.split("#")[0], v) for k, v in spots.items())
        )
        data = base64.b64encode(png).decode()
        return (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
            f'aria-label="{escape(title, quote=True)}"><image width="{width}" height="{height}" '
            f'href="data:image/png;base64,{data}"/>{labels}'
            f'{"".join(note.draw(camera) for note in self.notes)}</svg>'
        )
