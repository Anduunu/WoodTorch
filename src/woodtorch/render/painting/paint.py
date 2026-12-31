from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch.mesh import vector
from woodtorch.render.camera import Camera
from woodtorch.render.colours import PAPER, WHITE
from woodtorch.render.item import Item
from woodtorch.render.painting._grain import _grain
from woodtorch.render.painting._hatching import _hatching
from woodtorch.render.painting._light import _LIGHT
from woodtorch.render.painting._noise import _noise
from woodtorch.render.painting._png import _png
from woodtorch.render.painting._rasterise import _rasterise
from woodtorch.render.painting._shadows import _shadows
from woodtorch.render.painting._thicken import _thicken
from woodtorch.render.painting._wobble import _wobble

_GRAPHITE, _HATCHING = (0.20, 0.19, 0.18), (0.42, 0.38, 0.36)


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
