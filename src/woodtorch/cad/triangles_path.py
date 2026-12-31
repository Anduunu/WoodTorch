from __future__ import annotations

from pathlib import Path


def triangles_path(step: Path) -> Path:
    return step.with_suffix(".triangles.json.gz")
