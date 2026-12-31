from __future__ import annotations

from torch import Tensor

from woodtorch.guides.pose import Pose
from woodtorch.guides.words.mm import mm
from woodtorch.guides.words.side_name import side_name
from woodtorch.mesh import vector
from woodtorch.render import Measure, Note


def _describe_sloping(new: Tensor, fixed: Tensor, pose: Pose) -> tuple[str, list[Note]]:
    """Where a sloping part goes, measured across the piece at each of its ends."""
    top = new[:, 2].max().item()
    upper = new[4:] if new[4:, 2].mean() > new[:4, 2].mean() else new[:4]
    ends = (upper[[0, 3]], upper[[1, 2]])
    if ends[0][:, 0].mean() > ends[1][:, 0].mean():
        ends = ends[::-1]
    choices = []
    for sign, datum in ((1, fixed[:, 1].min().item()), (-1, fixed[:, 1].max().item())):
        corners = [end[(end[:, 1] * sign).argmax()] for end in ends]
        choices.append((max(abs(c[1].item() - datum) for c in corners), datum, corners, -sign))
    _, datum, corners, way = max(choices, key=lambda c: c[0])
    across = side_name(pose.rotation[1] * way)
    notes, texts = [], []
    for corner, sign in zip(corners, (-1, 1)):
        start, end = corner.clone(), corner.clone()
        start[1], start[2], end[2] = datum, top, top
        size = abs(corner[1].item() - datum)
        notes.append(Measure(start, end, vector(sign, 0, 0), mm(size), gap=24))
        texts.append(f"{mm(size)} at the {side_name(pose.rotation[0] * sign)}")
    level = all(
        abs(a - b) < 0.5
        for a, b in (
            (new[:, 0].min().item(), fixed[:, 0].min().item()),
            (new[:, 0].max().item(), fixed[:, 0].max().item()),
        )
    )
    words = f"From the {across} edge to its outer corner, measure {' and '.join(texts)}."
    return ("Keep both ends level. " if level else "") + words, notes
