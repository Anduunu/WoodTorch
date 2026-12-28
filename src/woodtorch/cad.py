"""Reads the CAD models of tools and turns them into triangles for drawing.

STEP files are the real models. Reading them needs build123d (the ``cad`` extra),
so each packaged model also has a ready-made triangle file beside it. That file
records which STEP file it came from, and is ignored if the STEP file changes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from woodtorch.mesh import Mesh

_TOLERANCE_MM, _TOLERANCE_RADIANS = 0.2, 0.25


def triangles_path(step: Path) -> Path:
    return step.with_suffix(".triangles.json.gz")


def _fingerprint(step: Path) -> str:
    return hashlib.sha256(step.read_bytes()).hexdigest()


def _read_step(step: Path) -> list[dict]:
    try:
        from build123d import import_step
    except ImportError as error:
        raise ImportError(
            f"Reading {step.name} needs the CAD library. Run: pip install woodtorch[cad]"
        ) from error
    model = import_step(str(step))
    parts = []
    for index, part in enumerate(model.children or [model]):
        faces = []
        for face in part.faces():
            points, triangles = face.tessellate(_TOLERANCE_MM, _TOLERANCE_RADIANS)
            corners = [[round(v, 3) for v in (p.X, p.Y, p.Z)] for p in points]
            faces.append([[corners[i] for i in triangle] for triangle in triangles])
        colour = tuple(part.color)[:3] if part.color else (0.6, 0.6, 0.62)
        parts.append(
            {
                "label": part.label or f"part {index + 1}",
                "colour": [round(c, 4) for c in colour],
                "faces": faces,
            }
        )
    return parts


def write_triangles(step: Path) -> Path:
    """Save a model's triangles beside its STEP file."""
    data = {"step_sha256": _fingerprint(step), "parts": _read_step(step)}
    path = triangles_path(step)
    text = json.dumps(data, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(text, mtime=0))
    return path


def triangles_are_current(step: Path) -> bool:
    path = triangles_path(step)
    if not path.exists():
        return False
    return json.loads(gzip.decompress(path.read_bytes()))["step_sha256"] == _fingerprint(step)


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
