from __future__ import annotations

from array import array

import torch

from woodtorch.mesh import Mesh


def mesh_bytes(mesh: Mesh) -> bytes:
    """A mesh as 11 small floats for each triangle: its corners, how light it is, and its body."""
    count = len(mesh.triangles)
    # Dark parts get a little tone, so that tools are easy to recognise. This matches paint.py.
    tone = 0.78 + 0.22 * mesh.colours.mean(-1, keepdim=True)
    rows = torch.cat((mesh.triangles.reshape(count, 9), tone, mesh.bodies[:, None].double()), -1)
    return array("f", rows.flatten().tolist()).tobytes()
