from __future__ import annotations

from torch import Tensor

from woodtorch.guides.pose import Pose
from woodtorch.guides.words.mm import mm
from woodtorch.guides.words.side_name import side_name
from woodtorch.mesh import vector
from woodtorch.render import Measure, Note


def _describe_level(new: Tensor, old: Tensor, pose: Pose) -> tuple[list[str], list[Note]]:
    """Where a part sits against another that points the same way or square to it."""
    new_low, new_high, old_low, old_high = new.amin(0), new.amax(0), old.amin(0), old.amax(0)
    words, notes, top = [], [], max(new_high[2], old_high[2]).item()
    for axis in (0, 1):
        low_side, high_side = side_name(-pose.rotation[axis]), side_name(pose.rotation[axis])
        at_low = (new_low[axis] - old_low[axis]).item()
        at_high = (old_high[axis] - new_high[axis]).item()
        level = [s for gap, s in ((at_low, low_side), (at_high, high_side)) if abs(gap) < 0.5]
        if level:
            words.append(f"level with the {' and '.join(level)}")
            continue
        from_low = low_side == "bottom" or abs(at_low) <= abs(at_high)
        gap, side = (at_low, low_side) if from_low else (at_high, high_side)
        words.append(f"{mm(gap)} from the {side}" if gap > 0 else f"{mm(-gap)} past the {side}")
        start, end = vector(0, 0, top), vector(0, 0, top)
        start[axis] = (old_low if from_low else old_high)[axis]
        end[axis] = (new_low if from_low else new_high)[axis]
        other = 1 - axis
        start[other] = end[other] = min(old_low[other], new_low[other]).item() if other == 1 else old_low[0]
        away = vector(0, -1, 0) if axis == 0 else vector(-1, 0, 0)
        notes.append(Measure(start, end, away, mm(abs(gap))))
    # Say measurements first, then what is level.
    words.sort(key=lambda w: w.startswith("level"))
    return words, notes
