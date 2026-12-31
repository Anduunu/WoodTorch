from __future__ import annotations

from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.shapes.lathe import lathe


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
