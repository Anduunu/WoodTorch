from __future__ import annotations

from typing import NamedTuple

from woodtorch.cutting_list.bar import Bar
from woodtorch.cutting_list.section import Section


class SectionCuts(NamedTuple):
    """What a section cuts, and from which lengths."""

    section: Section
    bars: tuple[Bar, ...]

    @property
    def new_bars(self) -> int:
        """How many lengths it starts."""
        return sum(bar.is_new for bar in self.bars)
