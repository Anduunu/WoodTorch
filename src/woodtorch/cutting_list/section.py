from __future__ import annotations

from typing import NamedTuple

from woodtorch.cutting_list.batch import Batch


class Section(NamedTuple):
    """The pieces that one part of a build needs, all from the same kind of wood."""

    name: str
    wood: str
    batches: tuple[Batch, ...]
