from __future__ import annotations

import gzip
import json
from pathlib import Path

from woodtorch.cad._fingerprint import _fingerprint
from woodtorch.cad.triangles_path import triangles_path


def triangles_are_current(step: Path) -> bool:
    path = triangles_path(step)
    if not path.exists():
        return False
    return json.loads(gzip.decompress(path.read_bytes()))["step_sha256"] == _fingerprint(step)
