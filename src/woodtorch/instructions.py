"""Turns a project's steps into a printable web page."""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path
from string import ascii_uppercase

import torch

from woodtorch.board import Board
from woodtorch.connections import Suitability
from woodtorch.drawing import direction_name, draw_cut, draw_join, draw_overview, number
from woodtorch.placement import PlacedBoard
from woodtorch.project import Connection, CutStep, JoinStep, Project

_STYLE = """
body{font:16px/1.5 system-ui,sans-serif;color:#2b2622;background:#fff;max-width:760px;
margin:0 auto;padding:24px 16px}
h1{margin:0 0 4px}h2{margin:36px 0 8px;border-bottom:2px solid #2b2622}h3{margin:0 0 6px}
svg{max-width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:4px 12px 4px 0;
border-bottom:1px solid #ddd4c8}
.step{border:1px solid #ddd4c8;border-radius:6px;padding:14px 16px;margin:14px 0;break-inside:avoid}
.step input{width:20px;height:20px;float:right}
.panels{display:flex;flex-wrap:wrap;gap:8px 24px}figure{margin:0;max-width:100%}
figcaption{font-size:13px;color:#6d6358}
.times{background:#2b2622;color:#fff;border-radius:4px;padding:1px 8px;font-size:14px}
.block{border-left:5px solid #b3401f;padding-left:12px;margin-top:20px}
.warn{background:#fbe9e2;border-radius:4px;padding:6px 10px}.why{color:#6d6358;font-size:14px}
"""


def _mm(value) -> str:
    return f"{number(value):.0f} mm"


def _size(board: Board) -> str:
    return " &times; ".join(f"{number(v):.0f}" for v in (board.length, board.width, board.thickness))


def _letter(index: int) -> str:
    repeats, index = divmod(index, 26)
    return ascii_uppercase[index] * (repeats + 1)


def _from_side(distance_low: float, distance_high: float, low: str, high: str) -> str:
    """Describe a position from the nearer side, or always upwards for heights."""
    from_low = distance_low <= distance_high or (low == "bottom" and distance_high >= 0.5)
    distance, side = (distance_low, low) if from_low else (distance_high, high)
    return f"level with the {side}" if distance < 0.5 else f"{distance:.0f} mm from the {side}"


def _position(part: PlacedBoard, bounds: list[PlacedBoard], towards: torch.Tensor) -> str:
    """Where a part sits within its stage, as seen in the drawing."""
    everything = torch.cat([p.corners for p in bounds]).detach()
    lows, highs = everything.amin(0).tolist(), everything.amax(0).tolist()
    sides = (("left", "right"), ("front", "back"), ("bottom", "top"))
    axes = [i for i in (2, 1, 0) if i != int(towards.abs().argmax())]

    def describe(low, high):
        return " and ".join(
            _from_side(low[i] - lows[i], highs[i] - high[i], *sides[i]) for i in axes
        )

    corners = part.corners.detach()
    along = part.rotation[:, 0].detach().abs()
    if along.max() > 0.9999:
        return describe(corners.amin(0).tolist(), corners.amax(0).tolist())
    edge = direction_name(-part.rotation[:, 1])
    start, end = (describe(corners[i].tolist(), corners[i].tolist()) for i in (0, 1))
    return f"one end of its {edge} edge is {start}; the other end is {end}"


def _screw_position(part: PlacedBoard, point: torch.Tensor) -> str:
    """Where to mark a screw, measured from the nearest end and edge of a part."""
    along, across, _ = ((point - part.position) @ part.rotation).tolist()
    width = number(part.board.width)
    from_start = along <= number(part.board.length) / 2
    distance = along if from_start else number(part.board.length) - along
    direction = part.rotation[:, 0] * (-1 if from_start else 1)
    edge_direction = part.rotation[:, 1] * (-1 if across <= width / 2 else 1)
    return (
        f"{distance:.0f} mm from the {direction_name(direction)} end, "
        f"{min(across, width - across):.0f} mm in from the {direction_name(edge_direction)} edge"
    )


class _Page:
    def __init__(self, project: Project) -> None:
        project.check()
        self.project = project
        named = [step for step in project.cuts if step.name is not None]
        self.piece_letters = {step.piece: _letter(i) for i, step in enumerate(named)}
        self.letters = {
            name: self.piece_letters[part.board] for name, part in project.parts.items()
        }
        self.done: set[str] = set()  # Parts already joined to something.

    def cut(self, step: CutStep) -> tuple[str, str]:
        near, far = number(step.piece.length), number(step.piece.far_length)
        lines = []
        if abs(near - far) < 0.5 and abs(number(step.piece.end_angle) - 90) < 0.01:
            lines.append(f"Measure {near:.0f} mm from the end and draw a square line across.")
        else:
            lines.append(
                f"From the end, mark {near:.0f} mm along the near edge and {far:.0f} mm along "
                "the far edge. Draw a line joining the two marks."
            )
        if step.name is None:
            title = "Trim the end"
            lines.append("Saw along the line and throw the small piece away.")
        else:
            letter = self.piece_letters[step.piece]
            title = f"Cut {escape(step.name)} ({letter})"
            lines.append(f"Saw just past the line, so that all of the line stays on {letter}.")
        if step.times > 1:
            lines.append(
                f"Do this {step.times} times. Measure each one from the newly cut end, "
                "not all at once, because the saw removes some wood each time."
            )
            title += f' <span class="times">&times;{step.times}</span>'
        letter = "" if step.name is None else self.piece_letters[step.piece]
        text = "".join(f"<p>{line}</p>" for line in lines)
        link = "of" if step.name is None else "from"
        return f"{title} {link} {escape(step.stock)}", text + draw_cut(step.board, step.piece, letter)

    def _towards(self, connection: Connection) -> torch.Tensor:
        joint = connection.joints[0]
        return -joint.parts[0].faces[joint.faces[0]].normal.detach()

    def _stage(self, connection: Connection, step: JoinStep) -> dict[str, PlacedBoard]:
        """The parts to show: one side of a mirrored pair, or everything."""
        parts, mirror = self.project.parts, step.mirror
        if mirror is None or not self._separate(step):
            return parts
        side = mirror.side if connection is step.connections[0] else mirror.other_side
        chosen = {n for n in (connection.a, connection.b)}
        chosen |= {n for n in parts if n.startswith(f"{side} ")}
        return {n: p for n, p in parts.items() if n in chosen}

    @staticmethod
    def _separate(step: JoinStep) -> bool:
        """Whether the two sides are made separately, rather than sharing a part."""
        first, *rest = step.connections
        return all({first.a, first.b}.isdisjoint((other.a, other.b)) for other in rest)

    def join(self, step: JoinStep) -> tuple[str, str]:
        first = step.connections[0]
        separate = step.mirror is not None and self._separate(step)
        # Two sides that share the top part fit in one drawing.
        together = len(step.connections) > 1 and all(c.a == first.a for c in step.connections)
        towards = self._towards(first)
        stage = self._stage(first, step)
        new = [n for n in (first.b, first.a) if n not in self.done]
        if len(new) == 2 and not self.done & set(stage):
            new = [first.b]  # The very first part has nothing to be positioned against.

        def label(name):
            plain = name
            if step.mirror is not None and step.mirror.applies_to(name):
                plain = name[len(step.mirror.side) + 1 :]
            return f"{escape(plain)} ({self.letters[name]})"

        lines = [
            f"Position the {label(n)}: {_position(stage[n], list(stage.values()), towards)}."
            for n in new
        ]
        if first.glued:
            lines.append("Spread wood glue where the two parts overlap, then press them together.")
        groups = [step.connections] if together else [(c,) for c in step.connections]
        if first.screws:
            shown = groups[0]
            screws = [s for c in shown for s in c.screws]
            length, diameter = (number(v) for v in screws[0].params[3:])
            count = f"{len(screws)} screw{'s' if len(screws) > 1 else ''}"
            lines.append(
                f"Mark and drill {'pilot holes' if len(screws) > 1 else 'a pilot hole'}, then drive "
                f"{count} ({diameter:g} &times; {length:g} mm) through {label(first.a)} into "
                f"{label(first.b)}{' on each side' if together else ''}."
            )
        text = "".join(f"<p>{line}</p>" for line in lines)
        if first.screws:
            part = self.project.parts[first.a]
            marks = "".join(
                f"<li>{_screw_position(part, torch.stack(torch.broadcast_tensors(*s.params[:3])))}</li>"
                for s in screws
            )
            text += f"<p>Screw positions on {label(first.a)}:</p><ol>{marks}</ol>"
        if step.note:
            text += f"<p><strong>Tip:</strong> {escape(step.note)}</p>"
        advice = min((c.advice for c in step.connections), key=lambda one: one.worst)
        good = advice.worst is Suitability.GOOD
        text += f'<p class="{"why" if good else "warn"}">{escape(str(advice))}</p>'

        panels = []
        for group in groups:
            stage = self._stage(group[0], step)
            under = [c.b for c in group]
            present = {group[0].a, *under} | (self.done & set(stage))
            screws = [
                torch.stack(torch.broadcast_tensors(*s.params[:3])) for c in group for s in c.screws
            ]
            panel_new = [n for n in (group[0].a, *under) if n not in self.done]
            drawing = draw_join(
                {n: p for n, p in stage.items() if n in present}, stage, group[0].a, under,
                self.letters, self._towards(group[0]), screws, panel_new,
                330 if len(groups) > 1 else 620,
            )
            caption = ""
            if separate:
                side = step.mirror.side if group[0] is first else step.mirror.other_side
                caption = f"<figcaption>{escape(side.capitalize())} side</figcaption>"
            panels.append(f"<figure>{drawing}{caption}</figure>")
        for connection in step.connections:
            self.done |= {connection.a, connection.b}
        times = ' <span class="times">&times;2, mirrored</span>' if separate else ""
        title = f"Join {label(first.a)} to {label(first.b)}{times}"
        return title, text + f'<div class="panels">{"".join(panels)}</div>'

    def lists(self) -> str:
        project = self.project
        boards = Counter((_size(b), b.wood.name) for b in project.stock.values())
        rows = [f"{n} &times; {escape(wood)} board, {size} mm" for (size, wood), n in boards.items()]
        connections = [c for step in project.joins for c in step.connections]
        screws = Counter(
            (number(s.params[4]), number(s.params[3])) for c in connections for s in c.screws
        )
        rows += [f"{n} &times; wood screw, {d:g} &times; {l:g} mm" for (d, l), n in screws.items()]
        tools = ["Tape measure", "Pencil", "Try square or combination square", "Tenon saw"]
        if screws:
            tools += ["Drill, with a bit for pilot holes (check the screw packet for the size)",
                      "Screwdriver or driver bit"]
        if any(c.glued for c in connections):
            rows.append("Wood glue")
            tools.append("Clamps")

        def items(values):
            return "<ul>" + "".join(f"<li>{v}</li>" for v in values) + "</ul>"

        pieces = "".join(
            f"<tr><td><b>{self.piece_letters[s.piece]}</b></td><td>{escape(s.name)}</td>"
            f"<td>{s.times}</td><td>{_size(s.piece)}</td></tr>"
            for s in project.cuts if s.name is not None
        )
        return (
            f"<h2>What you need</h2><h3>Materials</h3>{items(rows)}<h3>Tools</h3>{items(tools)}"
            "<h2>Parts</h2><table><tr><th></th><th>Part</th><th>How many</th>"
            f"<th>Length &times; width &times; thickness (mm)</th></tr>{pieces}</table>"
        )

    def render(self) -> str:
        project = self.project
        body, block, heading = [], None, None
        for count, step in enumerate(project.steps, 1):
            is_cut = isinstance(step, CutStep)
            section = "Cut the parts" if is_cut else "Put it together"
            if section != heading:
                body.append(f"<h2>{section}</h2>")
                heading = section
            mirror = None if is_cut else step.mirror
            if mirror is not None and mirror is not block and self._separate(step):
                body.append(
                    f'<p class="block"><b>Make two: {escape(mirror.side)} and '
                    f"{escape(mirror.other_side)}.</b> They are mirror images, so follow the "
                    "matching drawing for each. The measurements are the same.</p>"
                )
            block = mirror
            title, content = self.cut(step) if is_cut else self.join(step)
            body.append(
                f'<section class="step"><input type="checkbox" aria-label="Step {count} done">'
                f"<h3>{count}. {title}</h3>{content}</section>"
            )
        if any(c.glued for step in project.joins for c in step.connections):
            body.append("<p>Leave the glue to dry for as long as the bottle says before use.</p>")
        everything = torch.cat([p.corners for p in project.parts.values()])
        width, depth, height = (everything.amax(0) - everything.amin(0)).tolist()
        name = escape(project.name)
        return (
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{name}</title><style>{_STYLE}</style></head><body><h1>{name}</h1>"
            f"<p>{width:.0f} mm wide, {depth:.0f} mm deep, {height:.0f} mm high. "
            "Measurements are rounded to the nearest millimetre.</p>"
            f"{draw_overview(project.parts, self.letters)}"
            '<p class="warn">WoodTorch does not check whether this design is strong or stable '
            "enough. Ask someone experienced before relying on it.</p>"
            f"{self.lists()}{''.join(body)}</body></html>\n"
        )


def instructions_html(project: Project) -> str:
    """Return step-by-step instructions as a single web page."""
    return _Page(project).render()


def save_instructions(project: Project, path: str | Path) -> Path:
    """Write the instructions to ``path``, creating its folder if needed."""
    path = Path(path)
    page = instructions_html(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
