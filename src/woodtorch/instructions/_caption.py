from __future__ import annotations

import re
from html import escape


def _caption(text: str) -> str:
    """Escaped text, with measurements in bold and never split across lines."""
    return re.sub(r"\d+(?:\.\d+)? mm", r'<span class="size">\g<0></span>', escape(text))
