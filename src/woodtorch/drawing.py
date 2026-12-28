"""Simple SVG drawings of cuts and assemblies. Export only: works in plain floats."""

from __future__ import annotations

import math
from html import escape

import torch
from torch import Tensor

from woodtorch.board import Board, cot_degrees
from woodtorch.placement import PlacedBoard

INK, FAINT, ACCENT = "#2b2622", "#a59b8f", "#b3401f"
WOOD, PALE, SECOND = "#e9c08a", "#f6efe4", "#cfdccb"


_HALO = 'font-weight="700" stroke="#fff" stroke-width="3" paint-order="stroke"'


def number(value: Tensor | float) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError("Instructions need one design, not a batch. Choose one first")
        return value.item()
    return float(value)


def _polygon(points, fill="none", stroke=INK, extra="") -> str:
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{path}" fill="{fill}" stroke="{stroke}" {extra}/>'


def _line(x1, y1, x2, y2, stroke=INK, extra="") -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" {extra}/>'
    )


def _text(x, y, text, size=13, anchor="middle", fill=INK, extra="") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{fill}" {extra}>{escape(text)}</text>'
    )


def _svg(width, height, body, label) -> str:
    return (
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" role="img" '
        f'aria-label="{escape(label, quote=True)}">{"".join(body)}</svg>'
    )


def _dimension(x1, y1, x2, y2, text) -> list[str]:
    """A measurement line, either horizontal or vertical."""
    if abs(y1 - y2) < 0.01:
        ends = [_line(x, y1 - 5, x, y1 + 5) for x in (x1, x2)]
        label = _text((x1 + x2) / 2, y1 + 17, text)
    else:
        ends = [_line(x1 - 5, y, x1 + 5, y) for y in (y1, y2)]
        x, y = x1 - 8, (y1 + y2) / 2
        label = _text(x, y, text, extra=f'transform="rotate(-90 {x:.1f} {y:.1f})"')
    return [_line(x1, y1, x2, y2), *ends, label]


def draw_cut(board: Board, piece: Board, letter: str) -> str:
    """The board from above, near edge at the bottom, with the cut marked."""
    width = number(board.width)
    at, far_at = number(piece.length), number(piece.far_length)
    start = width * number(cot_degrees(board.start_angle))
    longest = max(number(board.length), start + number(board.far_length))
    left = min(0.0, start)
    shown = min(longest, max(max(at, start + far_at) * 1.25, 3 * width))
    scale = min(660 / (shown - left), 150 / width)
    x0, top = 20 - left * scale, 40
    bottom = top + width * scale

    def x(value):
        return x0 + value * scale

    far_line = start + far_at
    cut_off = shown < longest - 1
    # The saw is drawn at least 3 pixels wide so that it can be seen.
    saw = 3 / scale
    if cut_off:
        rest_near = rest_far = shown + 6 / scale
    else:
        rest_near, rest_far = number(board.length), start + number(board.far_length)
    body = [
        _polygon(
            [(x(at), bottom), (x(rest_near), bottom), (x(rest_far), top), (x(far_line), top)],
            PALE, FAINT,
        ),
        _polygon([(x(0), bottom), (x(at), bottom), (x(far_line), top), (x(start), top)], WOOD),
        _polygon(
            [(x(at), bottom), (x(at + saw), bottom), (x(far_line + saw), top), (x(far_line), top)],
            ACCENT, ACCENT,
        ),
        _text(x((at + start + far_line) / 4), (top + bottom) / 2 + 5, letter, 15, extra='font-weight="700"'),
    ]
    if cut_off:
        step = (bottom - top) / 4
        zigzag = [(x(shown) + (4 if i % 2 else -4), top + i * step) for i in range(5)]
        body.append(_polygon([*zigzag, (x(shown) + 9, bottom), (x(shown) + 9, top)], "#fff", "#fff"))
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zigzag)
        body.append(f'<polyline points="{path}" fill="none" stroke="{FAINT}"/>')
    body += _dimension(x(0), bottom + 16, x(at), bottom + 16, f"{at:.0f} mm")
    if abs(start) > 0.5 or abs(far_line - at) > 0.5:
        body += [
            _line(x(start), top - 12, x(far_line), top - 12),
            *(_line(v, top - 17, v, top - 7) for v in (x(start), x(far_line))),
            _text(x((start + far_line) / 2), top - 20, f"{far_at:.0f} mm"),
        ]
    return _svg(700, bottom + 42, body, f"Cut {letter} at {at:.0f} mm")


class View:
    """Looks at the project from the direction ``towards``, which points at the viewer."""

    def __init__(self, towards: Tensor) -> None:
        self.towards = torch.nn.functional.normalize(towards.double(), dim=0)
        # Page-up is world up, or the back when looking from above or below.
        up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        if abs(self.towards[2]) > 0.99:
            up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        up = up - (up @ self.towards) * self.towards
        self.up = torch.nn.functional.normalize(up, dim=0)
        self.right = torch.linalg.cross(self.up, self.towards)

    def flatten(self, points: Tensor) -> list[tuple[float, float]]:
        points = points.detach().double()
        return list(zip((points @ self.right).tolist(), (points @ self.up).tolist()))


def _is_in_front(a: PlacedBoard, b: PlacedBoard, towards: Tensor) -> bool | None:
    """Whether ``a`` can hide ``b``. ``None`` if neither hides the other."""
    for first, second, answer in ((a, b, True), (b, a, False)):
        corners = first.corners.detach().double()
        for face in second.faces.values():
            normal = face.normal.detach().double()
            facing = (normal @ towards).item()
            if abs(facing) < 1e-6:
                continue
            outside = (corners - face.corners[0].detach().double()) @ normal
            if (outside > -0.01).all():
                return answer if facing > 0 else not answer
    return None


def back_to_front(parts: dict[str, PlacedBoard], towards: Tensor) -> list[str]:
    """Part names in drawing order."""
    behind = {name: set() for name in parts}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            in_front = _is_in_front(parts[a], parts[b], towards)
            if in_front is not None:
                front, back = (a, b) if in_front else (b, a)
                behind[front].add(back)
    order: list[str] = []
    while len(order) < len(names):
        waiting = [n for n in names if n not in order]
        ready = [n for n in waiting if behind[n] <= set(order)]
        order += ready or waiting[:1]
    return order


def _hull(points):
    points = sorted({(round(x, 4), round(y, 4)) for x, y in points})

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) > 1 and (
                (chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])
            ) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return half(points) + half(reversed(points))


def _fit(points, width, height, margin):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    scale = min(
        (width - 2 * margin) / (max(xs) - min(xs)), (height - 2 * margin) / (max(ys) - min(ys))
    )
    page_height = (max(ys) - min(ys)) * scale + 2 * margin
    page_width = (max(xs) - min(xs)) * scale + 2 * margin

    def place(point):
        return margin + (point[0] - min(xs)) * scale, margin + (max(ys) - point[1]) * scale

    return place, page_width, page_height


def draw_overview(parts: dict[str, PlacedBoard], letters: dict[str, str]) -> str:
    """The finished piece from the front, above and to one side."""
    view = View(torch.tensor([-0.55, -1.0, 0.45]))
    everything = [p for part in parts.values() for p in view.flatten(part.corners)]
    place, width, height = _fit(everything, 460, 460, 20)
    body, labels = [], []
    for name in back_to_front(parts, view.towards):
        best = None
        for face in parts[name].faces.values():
            facing = (face.normal.detach().double() @ view.towards).item()
            if facing <= 1e-6:
                continue
            flat = [place(p) for p in view.flatten(face.corners)]
            shade = 0.72 + 0.28 * facing
            colour = "#" + "".join(f"{int(v * shade):02x}" for v in (240, 205, 155))
            body.append(_polygon(flat, colour, extra='stroke-linejoin="round"'))
            if best is None or facing > best[0]:
                best = (facing, flat)
        cx, cy = (sum(p[i] for p in best[1]) / 4 for i in (0, 1))
        labels.append(_text(cx, cy + 4, letters[name], 12, extra='font-weight="700"'))
    return _svg(width, height, body + labels, "The finished piece")


def draw_join(
    parts: dict[str, PlacedBoard],
    bounds: dict[str, PlacedBoard],
    top: str,
    under: list[str],
    letters: dict[str, str],
    towards: Tensor,
    screws: list[Tensor],
    new: list[str],
    max_width: float,
) -> str:
    """Parts seen square to a joint, from the side the screws go in.

    ``bounds`` holds every part of this stage, so its drawings share one scale.
    """
    view = View(towards)
    outline = [p for part in bounds.values() for p in view.flatten(part.corners)]
    place, width, height = _fit(outline, max_width, 380, 46)
    order = back_to_front(parts, view.towards)
    shapes = {n: [place(p) for p in _hull(view.flatten(parts[n].corners))] for n in order}
    body = []
    for name in order:
        if order.index(name) > order.index(top):
            body.append(_polygon(shapes[name], stroke=FAINT, extra='stroke-dasharray="2 3"'))
        else:
            fill = WOOD if name == top else SECOND if name in under else PALE
            body.append(_polygon(shapes[name], fill, INK if name == top or name in under else FAINT))
    body += [_polygon(shapes[name], extra='stroke-dasharray="6 4"') for name in under]
    for name in [top, *under]:
        cx, cy = (sum(p[i] for p in shapes[name]) / len(shapes[name]) for i in (0, 1))
        body.append(_text(cx, cy + 5, letters[name], 14, extra=_HALO))

    # Show how far the new part is from the bottom of the drawing.
    low = place((0, min(p[1] for p in outline)))[1]
    high = place((0, max(p[1] for p in outline)))[1]
    for name in new:
        flat = shapes[name]
        edge = max(p[1] for p in flat)
        level = sum(abs(p[1] - edge) < 0.5 for p in flat) > 1
        level_with_top = min(p[1] for p in flat) - high < 1
        if level and low - edge > 1 and not level_with_top:
            scale = (height - 92) / (max(p[1] for p in outline) - min(p[1] for p in outline))
            body += _dimension(26, low, 26, edge, f"{(low - edge) / scale:.0f} mm")
            body.append(_line(31, edge, min(p[0] for p in flat), edge, FAINT, 'stroke-dasharray="2 3"'))

    for count, point in enumerate(screws, 1):
        x, y = place(view.flatten(point.unsqueeze(0))[0])
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{ACCENT}"/>')
        body.append(_text(x + 7, y - 5, str(count), 12, "start", ACCENT, _HALO))

    names = {}
    for sign, side in ((1, 1), (-1, -1)):
        names["up", side] = direction_name(view.up * sign)
        names["right", side] = direction_name(view.right * sign)
    body += [
        _text(width / 2, 14, names["up", 1].upper(), 10, fill=FAINT),
        _text(width / 2, height - 6, names["up", -1].upper(), 10, fill=FAINT),
        _text(width - 4, height - 6, names["right", 1].upper(), 10, "end", FAINT),
        _text(4, height - 6, names["right", -1].upper(), 10, "start", FAINT),
    ]
    return _svg(width, height, body, f"Joining {letters[top]} to {', '.join(letters[n] for n in under)}")


def direction_name(direction: Tensor) -> str:
    """The side of the piece that a direction mostly points to."""
    axis = int(direction.abs().argmax())
    low, high = (("left", "right"), ("front", "back"), ("bottom", "top"))[axis]
    return high if math.copysign(1, direction[axis].item()) > 0 else low
