from __future__ import annotations

from pathlib import Path

_TOLERANCE_MM, _TOLERANCE_RADIANS = 0.2, 0.25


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
