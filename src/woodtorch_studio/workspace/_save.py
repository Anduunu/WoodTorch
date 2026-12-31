from __future__ import annotations

import os
import threading
from pathlib import Path


def _save(path: Path, data: str | bytes) -> None:
    """Write beside the file first, so that a crash can't leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_suffix(f".{threading.get_ident()}.new")
    beside.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    os.replace(beside, path)
