from __future__ import annotations

from typing import NamedTuple


class Reply(NamedTuple):
    """Part of an answer. ``kind`` is "text", or "doing" for a short progress note."""

    kind: str
    text: str
