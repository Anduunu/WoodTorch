from __future__ import annotations

from collections.abc import Sequence

import torch

from woodtorch.mesh.mesh import Mesh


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
