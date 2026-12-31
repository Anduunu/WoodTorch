from __future__ import annotations

import gzip
import json
from pathlib import Path

from woodtorch.cad._fingerprint import _fingerprint
from woodtorch.cad._read_step import _read_step
from woodtorch.cad.triangles_path import triangles_path


def write_triangles(step: Path) -> Path:
    """Save a model's triangles beside its STEP file."""
    data = {"step_sha256": _fingerprint(step), "parts": _read_step(step)}
    path = triangles_path(step)
    text = json.dumps(data, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(text, mtime=0))
    return path
