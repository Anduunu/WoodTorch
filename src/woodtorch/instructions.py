"""Lays out a project's steps as a printable, picture-led booklet."""

from __future__ import annotations

import base64
import re
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import torch

from woodtorch.guides import (
    Card, Need, Workshop, make_cards, number, piece_item, shortened, tool_item, tool_key, wood,
)
from woodtorch.mesh import vector
from woodtorch.needs import Supplies, screws_needed
from woodtorch.project import CutStep, Project
from woodtorch.render import WHITE, Item, Scene
from woodtorch.tools import Clamp, Tool

_STYLE = Path(__file__).with_name("booklet.css")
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


# The page opens with only the plan. Choosing something shows that and hides the rest.
# Without JavaScript, and on paper, everything is shown in full.
_CHOOSING = """
const steps = [...document.querySelectorAll(".step")];
const panels = [...steps, ...document.querySelectorAll(".panel")];
const strips = [...document.querySelectorAll(".strip")];
const stages = [...document.querySelectorAll(".stage")];
const start = document.querySelector(".start");
const key = "woodtorch " + steps.map(step => step.querySelector("h3").textContent).join("|");
const isDone = id => document.getElementById(id).querySelector("input").checked;
const idsIn = strip => [...strip.querySelectorAll("a")].map(link => link.hash.slice(1));
let done = [];
try { done = JSON.parse(localStorage.getItem(key)) || []; } catch {}
function choose() {
  const chosen = panels.find(panel => "#" + panel.id === location.hash);
  document.body.classList.toggle("reading", steps.includes(chosen));
  for (const panel of panels) panel.classList.toggle("open", panel === chosen);
  strips.forEach((strip, i) => {
    const here = !!chosen && idsIn(strip).includes(chosen.id);
    strip.classList.toggle("open", here);
    stages[i].toggleAttribute("aria-current", here);
    for (const link of strip.querySelectorAll("a"))
      link.toggleAttribute("aria-current", link.hash === location.hash);
  });
  if (!chosen) return;
  chosen.focus({preventScroll: true});
  (steps.includes(chosen) ? document.querySelector(".plan") : chosen).scrollIntoView();
}
function showTicks() {
  strips.forEach((strip, i) => {
    const ids = idsIn(strip), next = ids.find(id => !isDone(id));
    for (const link of strip.querySelectorAll("a"))
      link.classList.toggle("done", isDone(link.hash.slice(1)));
    stages[i].classList.toggle("done", !next);
    stages[i].hash = next || ids[0];
  });
  const next = steps.find(step => !isDone(step.id));
  start.hash = (next || steps[0]).id;
  start.textContent = !next ? "Look again" : steps.some(step => isDone(step.id)) ? "Carry on" : "Start building";
}
for (const step of steps) {
  const box = step.querySelector("input");
  box.checked = done.includes(step.id);
  box.onchange = () => {
    showTicks();
    done = steps.map(one => one.id).filter(isDone);
    try { localStorage.setItem(key, JSON.stringify(done)); } catch {}
  };
}
document.body.classList.add("choosing");
addEventListener("hashchange", choose);
showTicks();
choose();
"""

_STAGES_PER_ROW = 5
_FINISHED_SIZE = 1.6  # How much bigger the last picture is than the others.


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
    """Escaped text, with measurements in bold and never split across lines."""
    return re.sub(r"\d+(?:\.\d+)? mm", r'<span class="size">\g<0></span>', escape(text))


def _tool_icon(pictures: _Pictures, tool: Tool) -> str:
    return pictures.icon(f"tool {tool.name} {tool.label}", tool_item(tool, vector(0, 0, 0)))


def _how_many(tool: Tool, clamps: int) -> str:
    return f"<b>{clamps}&times;</b> " if isinstance(tool, Clamp) and clamps > 1 else ""


def _most_clamps(tool: Tool, cards: Sequence[tuple[str, Card]]) -> int:
    """How many of this clamp are used at once, in the step that needs the most."""
    return max((card.clamps for _, card in cards if tool in card.tools), default=1)


def _tool_tiles(pictures: _Pictures, title: str, tools: list[Tool], cards: Sequence[tuple[str, Card]]) -> str:
    """A titled group of tools for the front of the booklet, or nothing if it is empty."""
    if not tools:
        return ""
    tiles = "".join(
        f'<div class="tile">{_tool_icon(pictures, tool)}{_how_many(tool, _most_clamps(tool, cards))}<b>{escape(tool.name)}</b>'
        + (f"<p><i>{escape(tool.label)}</i></p>" if tool.label else "")
        + f"<p>{escape(tool.use)}</p>"
        + (f'<p class="safe">{escape(tool.safety)}</p>' if tool.safety else "")
        + "</div>"
        for tool in tools
    )
    return f'<h3 class="group">{escape(title)}</h3><div class="grid small">{tiles}</div>'


def _need(pictures: _Pictures, need: Need) -> str:
    icon = pictures.icon(f"need {need.label}", need.item)
    return f'<div class="need">{icon}<b>{need.count}&times;</b> {escape(need.label)}</div>'


def _step(pictures: _Pictures, count: int, total: int, card: Card, ending: str = "") -> str:
    badge = f'<span class="badge">{escape(card.badge.replace("x", chr(215), 1))}</span>' if card.badge else ""
    get = "".join(_need(pictures, need) for need in card.needs) + "".join(
        f'<div class="need tool">{_tool_icon(pictures, tool)}{_how_many(tool, card.clamps)}{escape(tool.name)}</div>'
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
    back = f'<a href="#step-{count - 1}">Back</a>' if count > 1 else ""
    onwards = f'<a href="#step-{count + 1}">Next</a>' if count < total else ""
    return (
        f'<section class="step" id="step-{count}" tabindex="-1"><div class="head">'
        f'<span class="count">{count}</span>'
        f'<h3>{escape(card.title)}</h3>{badge}<span class="where">{escape(card.place)} '
        f"&middot; step {count} of {total}</span></div>"
        f'{get}{warning}<div class="grid">{actions}</div>{ending}'
        f'<div class="turn">{back}<a href="#plan">The plan</a>{onwards}</div></section>'
    )


def _plan(pictures: _Pictures, project: Project, shop: Workshop, cards: list) -> str:
    """The build at a glance, then a strip of steps for each stage.

    A stage is a join and the cuts it needs. Every stage is drawn from the same angle,
    so that you can watch the piece grow. The last picture is the finished piece.
    """
    everything = torch.cat([part.corners for part in project.parts.values()])
    stages: list[tuple[str, str, float]] = []  # Section, page code and relative width.
    built: set[str] = set()
    strips, links, first = "", "", 1
    for count, ((section, step), (_, card)) in enumerate(zip(project.build_order(), cards), 1):
        link = f'<a href="#step-{count}" aria-label="Step {count}: {escape(card.title)}">'
        if isinstance(step, CutStep):
            if step.name is None:
                icon, words = pictures.icon(f"waste {count}", piece_item(step.piece)), "Trim"
            else:
                item = piece_item(step.piece, shop.letter_of(step.piece))
                icon, words = pictures.icon(f"need {step.name}", item), "Cut"
                words += f" {step.times}" if step.times > 1 else ""
            links += f"{link}{icon}<span>{words}</span></a>"
            continue
        last = len(stages) + 1 == len(project.joins)
        names = {name for c in step.connections for name in (c.a, c.b)}
        items = [
            wood(part.corners, bright=last or name in names - built)
            for name, part in project.parts.items() if name in built | names
        ]
        built |= names
        size = _FINISHED_SIZE if last else 1.0
        title = "The finished piece" if last else f"Stage {len(stages) + 1}: {card.title}"
        picture = pictures.add(
            Scene(items, focus=[everything]), round(240 * size), round(290 * size), title, margin=8
        )
        stages.append((
            section, f'<a class="stage{" finished" if last else ""}" style="flex:{size:g}" href="#step-{first}">{picture}</a>', size
        ))
        strips += f'<nav class="strip" aria-label="Steps in this stage">{links}{link}<span>Join</span></a></nav>'
        links, first = "", count + 1

    # A short build fits on one line. A longer one starts a new line for each section.
    page, row = "", 0
    for index, (section, code, size) in enumerate(stages):
        new_section = index == 0 or stages[index - 1][0] != section
        new_row = row == _STAGES_PER_ROW or (new_section and len(stages) > _STAGES_PER_ROW)
        if index == 0 or new_row:
            page += "</div></section></div>" if index else ""
            page += '<div class="row">'
            row = 0
        elif new_section:
            page += "</div></section>"
        if index == 0 or new_row or new_section:
            # Add up the widths of the pictures that share this heading.
            widths = 0.0
            for other, _, width in stages[index : index + _STAGES_PER_ROW - row]:
                if other != section:
                    break
                widths += width
            page += f'<section style="flex:{widths:g}"><h3>{escape(section)}</h3><div class="stages">'
        page += code
        row += 1
    page += "</div></section></div>"
    return f'<nav class="plan" id="plan" aria-label="The plan">{page}</nav>{strips}'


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
    if any(c.glued for step in project.joins for c in step.connections):
        tile = f'<div class="tile">{_tool_icon(pictures, project.toolbox.glue)}<b>wood glue</b></div>'
        have, buy = (have, buy + tile) if supplies is None else (have + tile, buy)
    have = f'<h2 class="page">Take from your workshop</h2><div class="grid small">{have}</div>' if have else ""
    buy = f'<div class="grid small">{buy}</div>' if buy else "<p>Nothing. You have it all in your workshop.</p>"
    return f'{have}<h2 class="page">What to buy</h2>{buy}'


def instructions_html(
    project: Project, shop_names: Mapping[str, str] | None = None, supplies: Supplies | None = None,
) -> str:
    """Return the instructions as a single web page.

    ``shop_names`` says what to ask for when buying each board, such as
    ``{"batten 1": "1x2"}``. Boards without one are described by their wood and size.
    ``supplies`` is what they already have, which is listed apart from what they must buy.
    """
    shop_names = shop_names or {}
    cards, shop, pictures = make_cards(project), Workshop(project), _Pictures()
    corners = torch.cat([part.corners for part in project.parts.values()])
    width, depth, height = (corners.amax(0) - corners.amin(0)).tolist()

    tools: dict[object, Tool] = {}
    for _, card in cards:
        for tool in card.tools:
            tools.setdefault(tool_key(tool), tool)
    everyday = [tool for tool in tools.values() if tool.everyday]
    others = [tool for tool in tools.values() if not tool.everyday]
    tool_groups = _tool_tiles(pictures, "Keep these beside you", everyday, cards) + _tool_tiles(
        pictures, "You'll also need" if everyday else "You'll need", others, cards
    )
    supply_tiles = _supply_tiles(pictures, project, cards, shop_names, supplies)
    pieces = "".join(
        f'<div class="tile">{pictures.icon(f"need {cut.name}", piece_item(cut.piece, key))}'
        f"<b>{key}: {cut.times}&times; {escape(cut.name)}</b><p>{_size(cut.piece)}</p></div>"
        for key, cut in shop.pieces.items()
    )
    dry = (
        "<p>Leave the glue to dry for as long as the bottle says before you use it.</p>"
        if any(c.glued for step in project.joins for c in step.connections) else ""
    )
    steps, current = "", ""
    for count, (section, card) in enumerate(cards, 1):
        if section != current:
            steps += f'<h2 class="section">{escape(section)}</h2>'
            current = section
        steps += _step(pictures, count, len(cards), card, dry if count == len(cards) else "")
    name = escape(project.name)
    page = (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{name}</title><style>{_styles()}</style></head><body><!--icons--><h1>{name}</h1>"
        f'<p class="about">{width:.0f} mm wide, {depth:.0f} mm deep and {height:.0f} mm high</p>'
        f"{_plan(pictures, project, shop, cards)}"
        '<p class="menu"><a class="start" href="#step-1">Start building</a>'
        '<a href="#prepare">What you need</a><a href="#pieces">All the pieces</a></p>'
        '<p class="caution">WoodTorch does not check whether this design is strong or stable '
        "enough. Ask someone experienced before relying on it.</p>"
        '<div class="panel" id="prepare" tabindex="-1">'
        "<h2>How to use this booklet</h2><p>Do the steps in order, and finish each check before "
        "moving on. In every picture, the <b>bright wood</b> is what you are working on. "
        "Measurements are in millimetres, rounded to the nearest one.</p>"
        f"{supply_tiles}"
        f'<h2 class="page">Your tools</h2>{tool_groups}'
        f'</div>{steps}<div class="panel" id="pieces" tabindex="-1"><h2 class="page">All the pieces</h2><div class="grid small">{pieces}</div></div>'
        f"<script>{_CHOOSING}</script></body></html>\n"
    )
    return pictures.fill_in(page)


def save_instructions(project: Project, path: str | Path) -> Path:
    """Write the instructions to ``path``, creating its folder if needed."""
    path = Path(path)
    page = instructions_html(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
