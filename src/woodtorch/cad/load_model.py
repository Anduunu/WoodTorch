from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

import torch

from woodtorch.cad._read_step import _read_step
from woodtorch.cad.triangles_are_current import triangles_are_current
from woodtorch.cad.triangles_path import triangles_path
from woodtorch.mesh import Mesh


@lru_cache(maxsize=64)
def load_model(step: Path) -> dict[str, Mesh]:
    """Return a model's parts by label."""
    if triangles_are_current(step):
        parts = json.loads(gzip.decompress(triangles_path(step).read_bytes()))["parts"]
    else:
        parts = _read_step(step)
    model = {}
    for part in parts:
        triangles = [t for face in part["faces"] for t in face]
        faces = [i for i, face in enumerate(part["faces"]) for _ in face]
        model[part["label"]] = Mesh(
            torch.tensor(triangles, dtype=torch.float64),
            torch.tensor(faces),
            torch.zeros(len(faces), dtype=torch.long),
            torch.tensor(part["colour"], dtype=torch.float64).expand(len(faces), 3),
        )
    return model
