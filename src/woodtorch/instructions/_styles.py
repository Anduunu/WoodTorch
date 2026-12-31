from __future__ import annotations

import base64
from pathlib import Path

_STYLE = Path(__file__).parents[1] / "booklet.css"
_FONTS = {400: "comic-mono.woff", 700: "comic-mono-bold.woff"}


def _styles() -> str:
    """The page styles, with the lettering inside so that it works offline."""
    faces = ""
    for weight, name in _FONTS.items():
        font = base64.b64encode((_STYLE.with_name("fonts") / name).read_bytes()).decode()
        faces += (
            f'@font-face{{font-family:"Comic Mono";font-weight:{weight};size-adjust:72%;'
            f'src:url(data:font/woff;base64,{font}) format("woff")}}\n'
        )
    return faces + _STYLE.read_text(encoding="utf-8")
