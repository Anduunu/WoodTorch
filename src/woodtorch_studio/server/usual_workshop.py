from __future__ import annotations

from pathlib import Path

from woodtorch_studio.server._here import _HERE


def usual_workshop(folder: Path) -> Path:
    """Where to save someone's workshop: in their copy of the WoodTorch repo, if they have one.

    Installed packages have no repo, so then it is with the rest of their work.
    """
    repo = _HERE.parents[1]
    return repo / "workshop" if (repo / "pyproject.toml").is_file() else folder
