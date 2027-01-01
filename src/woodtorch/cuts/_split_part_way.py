from __future__ import annotations

from torch import Tensor

from woodtorch._tensors import require
from woodtorch.board import DIMENSION, OPPOSITE, Board, Lap, Slot
from woodtorch.cuts.cut import Cut
from woodtorch.operation import Operation

_ENDS = ("start", "end")
_CLOSE = 0.01  # Millimetres. Cuts that meet within this are neat.


def _split_part_way(board: Board, cut: Cut, operation: Operation) -> tuple[Board, Board | None]:
    """Cut into ``board`` and stop, which leaves a slot.

    If it meets a slot that is already there, the block between them falls off: the board is then
    L-shaped, and the block is the second result.

    Each end of a board can have one cut across it (the shoulder) and one into its end (the cheek).
    """
    waste = cut.waste
    into_end = cut.into in _ENDS
    if not into_end and cut.direction != "across":
        raise ValueError("A cut that stops part way must go across the board or into one of its ends. Long grooves aren't possible yet")

    at, angle, kerf, depth = operation.params
    across, through = getattr(board, DIMENSION[cut.measured_from]), getattr(board, DIMENSION[cut.into])
    near, far = (at - kerf, at) if waste == cut.measured_from else (at, at + kerf)
    end = cut.into if into_end else waste
    require(angle == 90, "A cut that stops part way can't be at an angle yet. Leave the angle out")
    require((near > 0) & (far < across), "Cut must leave wood on each side of it")
    require((depth > 0) & (depth < through), "This cut must stop before it comes out of the other side. To go right through, leave the depth out")
    require((getattr(board, f"{end}_angle") - 90).abs() < 1e-6, "Cuts that stop part way need a square end for now. Cut this end square first")
    if any(lap.end == end for lap in board.laps):
        raise ValueError(f"There is already a lap at the {end} of this board")
    others = [slot for slot in board.slots if slot.end == end]
    if any((slot.into == end) == into_end for slot in others):
        raise ValueError(f"There is already a cut like this at the {end} of this board")

    slot = Slot(end, cut.into, cut.measured_from, near, far, depth)
    same = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
    }
    if others:
        shoulder, cheek = (others[0], slot) if into_end else (slot, others[0])
        block = _block_between(board, shoulder, cheek)
        if block is not None:
            lap, sizes = block
            rest = tuple(one for one in board.slots if one.end != end)
            return (
                Board._from_operation(operation, 0, **same, laps=(*board.laps, lap), slots=rest),
                Board._from_operation(operation, 1, **{**same, "start_angle": angle, "end_angle": angle, **sizes}),
            )
    return Board._from_operation(operation, 0, **same, laps=board.laps, slots=(*board.slots, slot)), None


def _block_between(board: Board, shoulder: Slot, cheek: Slot) -> tuple[Lap, dict[str, Tensor]] | None:
    """The lap that two cuts leave, and the sizes of the block that falls off. ``None`` if they don't meet."""
    side, end = shoulder.into, shoulder.end
    size = DIMENSION[side]
    if DIMENSION[cheek.measured_from] != size:
        raise ValueError(
            f"These two cuts don't make a lap. One goes into the {side}, so measure the one into the {end} from the "
            f"{side} or the {OPPOSITE[side]}"
        )
    # Both measured from the corner that falls off.
    length, whole_length = shoulder.sides_from(end, board.length)
    deep, whole_deep = cheek.sides_from(side, getattr(board, size))
    if not bool(((shoulder.depth >= deep - _CLOSE) & (cheek.depth >= length - _CLOSE)).any()):
        return None
    # Anything else leaves a crumb in the corner, or a slot that weakens it.
    neat = ((shoulder.depth - whole_deep).abs() <= _CLOSE) & ((cheek.depth - whole_length).abs() <= _CLOSE)
    require(
        neat,
        f"These two cuts don't meet neatly in the corner. Make the one into the {side} {_sizes(whole_deep)} mm deep and the one "
        f"into the {end} {_sizes(whole_length)} mm deep. If those aren't the sizes you expect, check that waste is the side "
        "that falls off, because the saw's kerf comes out of it",
    )
    return Lap(end, side, whole_length, whole_deep), {"length": length, size: deep}


def _sizes(values: Tensor) -> str:
    return " or ".join(f"{value:g}" for value in values.detach().round(decimals=2).unique().tolist())
