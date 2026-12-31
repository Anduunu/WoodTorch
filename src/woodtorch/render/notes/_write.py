from __future__ import annotations

from html import escape

from woodtorch.render.colours import INK
from woodtorch.render.notes._text_width import _text_width


# Notes drawn on top of a picture. Each returns SVG for a given camera.


def _write(x: float, y: float, text: str, size: float = 21) -> str:
    """Lettering on a patch of paper, so that no line can be mistaken for a digit."""
    width = _text_width(text, size) + 6
    return (
        f'<rect x="{x - width / 2:.1f}" y="{y - size * 0.45:.1f}" width="{width:.1f}" '
        f'height="{size * 0.9:.1f}" rx="6" fill="#fffdf8"/>'
        f'<text x="{x:.1f}" y="{y + size * 0.3:.1f}" font-size="{size}" text-anchor="middle" '
        f'fill="{INK}">{escape(text)}</text>'
    )
