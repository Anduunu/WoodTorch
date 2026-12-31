from __future__ import annotations

from pathlib import Path

from woodtorch.instructions.instructions_html import instructions_html
from woodtorch.project import Project


def save_instructions(project: Project, path: str | Path) -> Path:
    """Write the instructions to ``path``, creating its folder if needed."""
    path = Path(path)
    page = instructions_html(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
