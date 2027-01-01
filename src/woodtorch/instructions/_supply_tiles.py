from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from html import escape

from woodtorch.guides import piece_item, shortened
from woodtorch.instructions._pictures import _Pictures
from woodtorch.instructions._size import _size
from woodtorch.instructions._tool_icon import _tool_icon
from woodtorch.jobs import SpreadGlue
from woodtorch.needs import Supplies, screws_needed
from woodtorch.project import Project


def _supply_tiles(pictures: _Pictures, project: Project, cards: list, shop_names: Mapping[str, str], supplies: Supplies | None) -> str:
    """The wood, screws and glue, with what they already have apart from what they must buy."""
    have = buy = ""
    owned = supplies or Supplies()
    stock = Counter(
        (name not in owned.boards, _size(b), b.wood.name, shop_names.get(name, "")) for name, b in project.stock.items()
    )
    # Long boards are shown shortened, as they would be too thin to see.
    boards = {(_size(b), b.wood.name): shortened(b) for b in project.stock.values()}
    for (to_buy, size, name, asked), count in stock.items():
        tile = (
            f'<div class="tile">{pictures.icon(f"stock {size}", piece_item(boards[size, name]))}'
            f"<b>{count}&times; {escape(name)} board</b>"
            + (f"<p><i>{escape(asked)}</i></p>" if asked else "")
            + f"<p>{size}</p></div>"
        )
        have, buy = (have, buy + tile) if to_buy else (have + tile, buy)
    items = {need.label: need.item for _, card in cards for need in card.needs}
    for (diameter, length), needed in screws_needed(project).items():
        label = f"screw {diameter:g} x {length:g} mm"
        got = min(needed, owned.screws.get((diameter, length), 0))
        tiles = [
            f'<div class="tile">{pictures.icon(f"need {label}", items[label])}<b>{count}&times; wood screw</b>'
            f"<p>{diameter:g} &times; {length:g} mm</p></div>" if count else "" for count in (got, needed - got)
        ]
        have, buy = have + tiles[0], buy + tiles[1]
    if any(c.glued for step in project.joins for c in step.connections) or any(isinstance(job, SpreadGlue) for task in project.tasks for job in task.every_job):
        tile = f'<div class="tile">{_tool_icon(pictures, project.toolbox.glue)}<b>wood glue</b></div>'
        have, buy = (have, buy + tile) if supplies is None else (have + tile, buy)
    buy += "".join(
        f'<div class="tile"><b>{escape(supply.name)}</b><p>{escape(supply.amount)}</p>' + (f"<p><i>{escape(supply.note)}</i></p>" if supply.note else "") + "</div>"
        for supply in project.supplies
    )
    have = f'<h2 class="page">Take from your workshop</h2><div class="grid small">{have}</div>' if have else ""
    buy = f'<div class="grid small">{buy}</div>' if buy else "<p>Nothing. You have it all in your workshop.</p>"
    return f'{have}<h2 class="page">What to buy</h2>{buy}'
