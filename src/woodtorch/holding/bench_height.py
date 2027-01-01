from __future__ import annotations

from woodtorch.cad import load_model
from woodtorch.tools import Workbench


def bench_height(bench: Workbench) -> float:
    """How high the top is above the floor. The model's origin is on its top."""
    low = min(mesh.points[:, 2].min().item() for mesh in load_model(bench.cad).values())
    return -low * bench.model_scale[2]
