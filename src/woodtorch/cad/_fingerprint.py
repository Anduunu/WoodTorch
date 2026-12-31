from __future__ import annotations

import hashlib
from pathlib import Path


def _fingerprint(step: Path) -> str:
    return hashlib.sha256(step.read_bytes()).hexdigest()
