"""Lays out a project's steps as a printable, picture-led booklet."""

from __future__ import annotations

import base64
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import torch

from woodtorch.guides import Card, Need, Workshop, make_cards, number, piece_item, shortened, tool_item, wood
from woodtorch.mesh import vector
from woodtorch.project import Project
from woodtorch.render import WHITE, Item, Scene
from woodtorch.tools import Tool

_STYLE = Path(__file__).with_name("booklet.css")
_FONT = Path(__file__).with_name("fonts") / "caveat.woff"


def _styles() -> str:
    """The page styles, with the handwriting font inside so that it works offline."""
    font = base64.b64encode(_FONT.read_bytes()).decode()
    return (
        '@font-face{font-family:"Caveat";font-weight:400 700;'
        f'src:url(data:font/woff;base64,{font}) format("woff")}}\n'
        + _STYLE.read_text(encoding="utf-8")
    )


# Folding a step hides everything except its title, any warning and its last picture.
# Steps start folded. Without JavaScript they stay open, so nothing is out of reach.
_FOLDING = """
const steps = [...document.querySelectorAll(".step")];
function fold(step, folded) {
  step.classList.toggle("folded", folded);
  step.querySelector(".fold").setAttribute("aria-expanded", !folded);
}
for (const step of steps)
  step.querySelector(".fold").onclick = () => fold(step, !step.classList.contains("folded"));
steps.forEach(step => fold(step, true));
for (const button of document.querySelectorAll("[data-fold]"))
  button.onclick = () => steps.forEach(step => fold(step, button.dataset.fold === "yes"));
"""


class _Pictures:
    """Collects pictures to draw, then draws them all at once."""

    def __init__(self) -> None:
        self._jobs: list = []
        self._icons: dict[str, int] = {}

    def add(self, scene: Scene, width: int, height: int, title: str, **options) -> str:
        """Return a placeholder, to be swapped for the finished picture."""
        self._jobs.append(lambda: scene.svg(width, height, title, **options))
        return f"\0{len(self._jobs) - 1}\0"

    def icon(self, name: str, item: Item) -> str:
        """A small picture, stored once however often it is used."""
        if name not in self._icons:
            self._icons[name] = len(self._jobs)
            self.add(Scene([item]), 108, 72, name, margin=8, background=WHITE, smallest=30)
        index = self._icons[name]
        return f'<svg viewBox="0 0 108 72" width="108" aria-hidden="true"><use href="#icon{index}"/></svg>'

    def fill_in(self, page: str) -> str:
        with ThreadPoolExecutor(4) as pool:
            drawn = list(pool.map(lambda job: job(), self._jobs))
        symbols = "".join(f'<g id="icon{i}">{drawn[i]}</g>' for i in self._icons.values())
        pieces = page.split("\0")
        pieces[1::2] = [drawn[int(index)] for index in pieces[1::2]]
        icons = f'<svg width="0" height="0" style="position:absolute"><defs>{symbols}</defs></svg>'
        return "".join(pieces).replace("<!--icons-->", icons)


def _size(board) -> str:
    sizes = (number(v) for v in (board.length, board.width, board.thickness))
    return " &times; ".join(f"{v:.0f}" for v in sizes) + " mm"


def _caption(text: str) -> str:
    """Escaped text, with measurements in plain type so that no digit is misread."""
    return re.sub(r"\d+(?:\.\d+)? mm", r'<span class="size">\g<0></span>', escape(text))


def _tool_icon(pictures: _Pictures, tool: Tool) -> str:
    return pictures.icon(f"tool {tool.name}", tool_item(tool, vector(0, 0, 0)))


def _tool_tiles(pictures: _Pictures, title: str, tools: list[Tool]) -> str:
    """A titled group of tools for the front of the booklet, or nothing if it is empty."""
    if not tools:
        return ""
    tiles = "".join(
        f'<div class="tile">{_tool_icon(pictures, tool)}<b>{escape(tool.name)}</b>'
        f"<p>{escape(tool.use)}</p>"
        + (f'<p class="safe">{escape(tool.safety)}</p>' if tool.safety else "")
        + "</div>"
        for tool in tools
    )
    return f'<h3 class="group">{escape(title)}</h3><div class="grid small">{tiles}</div>'


def _need(pictures: _Pictures, need: Need) -> str:
    icon = pictures.icon(f"need {need.label}", need.item)
    return f'<div class="need">{icon}<b>{need.count}&times;</b> {escape(need.label)}</div>'


def _step(pictures: _Pictures, count: int, total: int, card: Card) -> str:
    badge = f'<span class="badge">{escape(card.badge.replace("x", chr(215), 1))}</span>' if card.badge else ""
    get = "".join(_need(pictures, need) for need in card.needs) + "".join(
        f'<div class="need tool">{_tool_icon(pictures, tool)}{escape(tool.name)}</div>'
        for tool in card.tools
        if not tool.everyday  # Listed once, at the front.
    )
    get = f'<div class="get">{get}</div>' if get else ""
    actions = ""
    for action in card.actions:
        picture = pictures.add(action.scene, 320, 250, f"{action.name}: {action.caption}")
        last = action is card.actions[-1]
        box = f'<input type="checkbox" aria-label="Step {count} done">' if last else ""
        actions += (
            f'<div class="action{" check" if last else ""}">{picture}<p>{box}'
            f'<span class="verb">{escape(action.name)}.</span>{_caption(action.caption)}</p></div>'
        )
    warning = f'<p class="warn">{escape(card.warning)}</p>' if card.warning else ""
    return (
        f'<section class="step"><div class="head"><button class="fold" aria-expanded="true" '
        f'aria-label="Show or hide the details of step {count}"></button><span class="count">{count}</span>'
        f'<h3>{escape(card.title)}</h3>{badge}<span class="where">{escape(card.place)} '
        f"&middot; step {count} of {total}</span></div>"
        f'{get}{warning}<div class="grid">{actions}</div></section>'
    )


def instructions_html(project: Project) -> str:
    """Return the instructions as a single web page."""
    cards, shop, pictures = make_cards(project), Workshop(project), _Pictures()
    finished = [
        wood(part.corners, f"{shop.letter(name)}#{name}") for name, part in project.parts.items()
    ]
    corners = torch.cat([part.corners for part in project.parts.values()])
    width, depth, height = (corners.amax(0) - corners.amin(0)).tolist()

    tools: dict[str, Tool] = {}
    for _, card in cards:
        for tool in card.tools:
            tools.setdefault(tool.name, tool)
    everyday = [tool for tool in tools.values() if tool.everyday]
    others = [tool for tool in tools.values() if not tool.everyday]
    tool_groups = _tool_tiles(pictures, "Keep these beside you", everyday) + _tool_tiles(
        pictures, "You'll also need" if everyday else "You'll need", others
    )
    stock = Counter((_size(b), b.wood.name) for b in project.stock.values())
    # Long boards are shown shortened, as they would be too thin to see.
    boards = {(_size(b), b.wood.name): shortened(b) for b in project.stock.values()}
    buy = "".join(
        f'<div class="tile">{pictures.icon(f"stock {size}", piece_item(boards[size, name]))}'
        f"<b>{count}&times; {escape(name)} board</b><p>{size}</p></div>"
        for (size, name), count in stock.items()
    )
    screws: Counter = Counter()
    for step in project.joins:
        for connection in step.connections:
            for joint in connection.screws:
                screws[number(joint.params[4]), number(joint.params[3])] += 1
    items = {need.label: need.item for _, card in cards for need in card.needs}
    for (diameter, length), count in screws.items():
        label = f"screw {diameter:g} x {length:g} mm"
        icon = pictures.icon(f"need {label}", items[label])
        buy += f'<div class="tile">{icon}<b>{count}&times; wood screw</b><p>{diameter:g} &times; {length:g} mm</p></div>'
    if any(c.glued for step in project.joins for c in step.connections):
        buy += f'<div class="tile">{_tool_icon(pictures, project.toolbox.glue)}<b>wood glue</b></div>'
    pieces = "".join(
        f'<div class="tile">{pictures.icon(f"need {cut.name}", piece_item(cut.piece, key))}'
        f"<b>{key}: {cut.times}&times; {escape(cut.name)}</b><p>{_size(cut.piece)}</p></div>"
        for key, cut in shop.pieces.items()
    )
    steps, current = "", ""
    for count, (section, card) in enumerate(cards, 1):
        if section != current:
            steps += f'<h2 class="section">{escape(section)}</h2>'
            current = section
        steps += _step(pictures, count, len(cards), card)
    name = escape(project.name)
    dry = (
        "<p>Leave the glue to dry for as long as the bottle says before you use it.</p>"
        if any(c.glued for step in project.joins for c in step.connections) else ""
    )
    page = (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{name}</title><style>{_styles()}</style></head><body><!--icons--><h1>{name}</h1>"
        f"<p>{width:.0f} mm wide, {depth:.0f} mm deep and {height:.0f} mm high. {len(cards)} steps.</p>"
        f'<div class="cover">{pictures.add(Scene(finished, floor=corners[..., 2].min().item()), 1000, 640, "The finished piece")}</div>'
        '<p class="warn">WoodTorch does not check whether this design is strong or stable enough. '
        "Ask someone experienced before relying on it.</p>"
        "<h2>How to use this booklet</h2><p>Do the steps in order, and finish each check before "
        "moving on. In every picture, the <b>bright wood</b> is what you are working on. "
        "Measurements are in millimetres, rounded to the nearest one.</p>"
        f'<h2 class="page">What to buy</h2><div class="grid small">{buy}</div>'
        f'<h2 class="page">Your tools</h2>{tool_groups}'
        '<p class="fold-all"><button data-fold="yes">Show main pictures only</button> '
        '<button data-fold="no">Show every detail</button></p>'
        f'{steps}{dry}<h2 class="page">All the pieces</h2><div class="grid small">{pieces}</div>'
        f"<script>{_FOLDING}</script></body></html>\n"
    )
    return pictures.fill_in(page)


def save_instructions(project: Project, path: str | Path) -> Path:
    """Write the instructions to ``path``, creating its folder if needed."""
    path = Path(path)
    page = instructions_html(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
