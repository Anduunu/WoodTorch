"""Triangle meshes for drawing. Export only: the geometry itself lives in boards."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

Colour = tuple[float, float, float]


def vector(*values: float) -> Tensor:
    return torch.tensor(values, dtype=torch.float64)


@dataclass(frozen=True, eq=False)
class Mesh:
    """Triangles, with the face and body each belongs to, and its colour.

    Lines are drawn between bodies, and where two faces of a body meet at a crease.
    """

    triangles: Tensor  # (n, 3, 3)
    faces: Tensor  # (n,)
    bodies: Tensor  # (n,)
    colours: Tensor  # (n, 3)

    def moved(self, position: Tensor, rotation: Tensor | None = None) -> Mesh:
        turned = self.triangles if rotation is None else self.triangles @ rotation.mT
        return Mesh(turned + position, self.faces, self.bodies, self.colours)

    @property
    def points(self) -> Tensor:
        return self.triangles.reshape(-1, 3)

    @property
    def bounds(self) -> tuple[Tensor, Tensor]:
        return self.points.amin(0), self.points.amax(0)


def join(meshes: Sequence[Mesh]) -> Mesh:
    """Combine meshes, keeping their faces and bodies distinct."""
    faces, bodies, next_face, next_body = [], [], 0, 0
    for mesh in meshes:
        faces.append(mesh.faces + next_face)
        bodies.append(mesh.bodies + next_body)
        next_face += int(mesh.faces.max()) + 1
        next_body += int(mesh.bodies.max()) + 1
    return Mesh(
        torch.cat([m.triangles for m in meshes]),
        torch.cat(faces),
        torch.cat(bodies),
        torch.cat([m.colours for m in meshes]),
    )


def hexahedron(corners: Tensor, colour: Colour, end_colour: Colour | None = None) -> Mesh:
    """A six-sided solid. ``corners`` are ordered as in ``PlacedBoard.corners``."""
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    index = torch.tensor([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    faces = torch.arange(6).repeat_interleave(2)
    colours = vector(*colour).repeat(12, 1)
    if end_colour is not None:
        colours[8:] = vector(*end_colour)
    corners = corners.detach().double()
    return Mesh(corners[index], faces, torch.zeros(12, dtype=torch.long), colours)


def block(low: Sequence[float], high: Sequence[float], colour: Colour) -> Mesh:
    (x0, y0, z0), (x1, y1, z1) = low, high
    flat = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return hexahedron(vector(*(v for z in (z0, z1) for x, y in flat for v in (x, y, z))).view(8, 3), colour)


def strip(start: Tensor, end: Tensor, width: float, height: float, colour: Colour) -> Mesh:
    """A thin flat bar lying on a level surface, such as a pencil line."""
    along = end - start
    side = vector(-along[1].item(), along[0].item(), 0)
    side = side / side.norm() * width / 2
    up = vector(0, 0, height)
    flat = [start - side, end - side, end + side, start + side]
    return hexahedron(torch.stack(flat + [p + up for p in flat]), colour)


def lathe(profile: Sequence[tuple[float, float]], colour: Colour, sides: int = 24) -> Mesh:
    """A round solid about z, from (radius, height) pairs listed upwards."""
    angles = [2 * math.pi * i / sides for i in range(sides)]
    rings = [[vector(r * math.cos(a), r * math.sin(a), z) for a in angles] for r, z in profile]
    triangles, faces = [], []
    for level, (low, high) in enumerate(zip(rings, rings[1:])):
        for i in range(sides):
            j = (i + 1) % sides
            triangles += [torch.stack((low[i], low[j], high[j])), torch.stack((low[i], high[j], high[i]))]
            faces += [level, level]
    for ring, face, flip in ((rings[0], len(profile), True), (rings[-1], len(profile) + 1, False)):
        for i in range(1, sides - 1):
            triangle = torch.stack((ring[0], ring[i], ring[i + 1]))
            triangles.append(triangle.flip(0) if flip else triangle)
            faces.append(face)
    count = len(triangles)
    return Mesh(
        torch.stack(triangles),
        torch.tensor(faces),
        torch.zeros(count, dtype=torch.long),
        vector(*colour).expand(count, 3),
    )


def screw_mesh(length: float, diameter: float) -> Mesh:
    """A countersunk wood screw with its tip at the origin and its head upwards."""
    r = diameter / 2
    head = min(diameter * 0.9, length / 4)
    profile = [(0.1, 0.0), (0.7 * r, diameter)]
    z, pitch = diameter, diameter * 0.55
    while z + pitch < length * 0.65:
        profile += [(r, z + pitch * 0.5), (0.7 * r, z + pitch)]
        z += pitch
    profile += [(0.75 * r, length - head), (2 * r, length - 0.4), (2 * r, length)]
    return lathe(profile, (0.86, 0.70, 0.30), sides=20)
