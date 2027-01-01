from dataclasses import dataclass, field

from woodtorch.jobs.act import Act


@dataclass(frozen=True, eq=False)
class CopyMarks(Act):
    """Mark a piece from another one instead of measuring it. ``across`` is whether any of the lines go square across it."""

    across: bool = field(default=False, kw_only=True)

    def how(self, kit):
        return [(("pencil", "square"), ""), (("pencil", "ruler"), "")] if self.across else [(("pencil",), "")]
