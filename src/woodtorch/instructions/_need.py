from __future__ import annotations

from html import escape

from woodtorch.guides import Need
from woodtorch.instructions._pictures import _Pictures


def _need(pictures: _Pictures, need: Need) -> str:
    icon = pictures.icon(f"need {need.label}", need.item)
    return f'<div class="need">{icon}<b>{need.count}&times;</b> {escape(need.label)}</div>'
