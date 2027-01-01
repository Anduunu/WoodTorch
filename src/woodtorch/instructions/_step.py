from __future__ import annotations

from html import escape

from woodtorch.guides import Card
from woodtorch.instructions._caption import _caption
from woodtorch.instructions._how_many import _how_many
from woodtorch.instructions._need import _need
from woodtorch.instructions._pictures import _Pictures
from woodtorch.instructions._tool_icon import _tool_icon


def _step(pictures: _Pictures, count: int, total: int, card: Card, ending: str = "") -> str:
    badge = f'<span class="badge">{escape(card.badge.replace("x", chr(215), 1))}</span>' if card.badge else ""
    get = "".join(_need(pictures, need) for need in card.needs) + "".join(
        f'<div class="need tool">{_tool_icon(pictures, tool)}{_how_many(tool, [card])}{escape(tool.name)}</div>'
        for tool in card.tools
        if not tool.everyday  # Listed once, at the front.
    )
    get = f'<div class="get">{get}</div>' if get else ""
    actions = ""
    for action in card.actions:
        picture = pictures.share(action.scene, 320, 250, f"{action.name}: {action.caption}")
        last = action is card.actions[-1]
        box = f'<input type="checkbox" aria-label="Step {count} done">' if last else ""
        actions += (
            f'<div class="action{" check" if last else ""}">{picture}<p>{box}'
            f'<span class="verb">{escape(action.name)}.</span>{_caption(action.caption)}</p></div>'
        )
    warning = f'<p class="warn">{escape(card.warning)}</p>' if card.warning else ""
    table = "".join(f"<tr><th>{escape(name)}</th><td>{_caption(text)}</td></tr>" for name, text in card.table)
    table = f'<table class="list">{table}</table>' if table else ""
    closing = f'<p class="after">{escape(card.closing)}</p>' if card.closing else ""
    back = f'<a href="#step-{count - 1}">Back</a>' if count > 1 else ""
    onwards = f'<a href="#step-{count + 1}">Next</a>' if count < total else ""
    return (
        f'<section class="step" id="step-{count}" tabindex="-1"><div class="head">'
        f'<span class="count">{count}</span>'
        f'<h3>{escape(card.title)}</h3>{badge}<span class="where">{escape(card.place)} '
        f"&middot; step {count} of {total}</span></div>"
        f'{get}{warning}{table}<div class="grid">{actions}</div>{closing}{ending}'
        f'<div class="turn">{back}<a href="#plan">The plan</a>{onwards}</div></section>'
    )
