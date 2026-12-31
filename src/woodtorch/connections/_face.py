from __future__ import annotations

from woodtorch.placement import Face, PlacedBoard


def _face(part: PlacedBoard, name: str) -> Face:
    faces = part.faces
    if name not in faces:
        raise ValueError(f"Unknown face {name!r}. Choose from: {', '.join(faces)}")
    return faces[name]
