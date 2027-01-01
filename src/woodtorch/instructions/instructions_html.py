from __future__ import annotations

from collections.abc import Mapping
from html import escape

import torch

from woodtorch.guides import Workshop, make_cards, board_item, piece_item, tool_key
from woodtorch.instructions._pictures import _Pictures
from woodtorch.instructions._plan import _plan
from woodtorch.instructions._size import _size
from woodtorch.instructions._step import _step
from woodtorch.instructions._styles import _styles
from woodtorch.instructions._supply_tiles import _supply_tiles
from woodtorch.instructions._tool_tiles import _tool_tiles
from woodtorch.needs import Supplies
from woodtorch.placement import PlacedBoard
from woodtorch.project import Project
from woodtorch.tools import Tool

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
    ) + "".join(
        f'<div class="tile">{pictures.icon(f"need {key}: {piece.name}", board_item(PlacedBoard(piece.board)))}'
        f"<b>{key}: {piece.count}&times; {escape(piece.name)}</b><p>{_size(piece.board)}</p></div>"
        for key, piece in shop.made.items()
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
