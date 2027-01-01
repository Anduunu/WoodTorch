from __future__ import annotations

from html import escape

import torch

from woodtorch.guides import Workshop, board_item, piece_item
from woodtorch.instructions._pictures import _Pictures
from woodtorch.project import CutStep, JoinStep, Project, Task
from woodtorch.render import Scene

_STAGES_PER_ROW = 5
_FINISHED_SIZE = 1.6  # How much bigger the last picture is than the others.


def _plan(pictures: _Pictures, project: Project, shop: Workshop, cards: list) -> str:
    """The build at a glance, then a strip of steps for each stage.

    A stage is a join and the cuts it needs, or all of a section's tasks. Every stage is drawn from the same angle,
    so that you can watch the piece grow. The last picture is the finished piece.
    """
    everything = torch.cat([part.corners for part in project.parts.values()])
    stages: list[tuple[str, str, float]] = []  # Section, page code and relative width.
    order = project.build_order()
    ends = [
        count for count, ((section, step), after) in enumerate(zip(order, [*order[1:], ("", None)]), 1)
        if isinstance(step, JoinStep) or (isinstance(step, Task) and not (isinstance(after[1], Task) and after[0] == section))
    ]
    built: set[str] = set()
    names: set[str] = set()
    strips, links, first = "", "", 1
    for count, ((section, step), (_, card)) in enumerate(zip(order, cards), 1):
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
        if isinstance(step, Task):
            names |= set(step.adds)
            links += f'{link}<b>{count}</b><span class="task">{escape(card.title)}</span></a>'
        else:
            names |= {name for c in step.connections for name in (c.a, c.b)}
            links += f"{link}<span>Join</span></a>"
        if count not in ends:
            continue
        last = count == ends[-1]
        new = names - built
        if not new and isinstance(step, Task):
            new = _examples(project, [task for _, task in order[first - 1 : count] if isinstance(task, Task)]) or built
        items = [
            board_item(part, bright=last or name in new)
            for name, part in project.parts.items() if name in built | names | new
        ]
        built, names = built | names, set()
        size = _FINISHED_SIZE if last else 1.0
        title = "The finished piece" if last else f"Stage {len(stages) + 1}: {section if isinstance(step, Task) else card.title}"
        picture = pictures.add(
            Scene(items, focus=[everything]), round(240 * size), round(290 * size), title, margin=8
        )
        stages.append((
            section, f'<a class="stage{" finished" if last else ""}" style="flex:{size:g}" href="#step-{first}">{picture}</a>', size
        ))
        strips += f'<nav class="strip" aria-label="Steps in this stage">{links}</nav>'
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


def _examples(project: Project, tasks: list[Task]) -> set[str]:
    """One part of each kind that these tasks make, for a section that only makes pieces."""
    kinds = {project.made[name].board for task in tasks for name in task.makes}
    found = {part.board: name for name, part in reversed(project.parts.items()) if part.board in kinds}
    return set(found.values())
