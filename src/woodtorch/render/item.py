from __future__ import annotations

from dataclasses import dataclass

from woodtorch.mesh import Mesh


@dataclass(frozen=True, eq=False)
class Item:
    """Something in a scene. A ``label`` is drawn on the part of it that shows.

    ``look`` is how it is coloured in: "paper" is left almost white, "wood" has its
    own colours and a grain, and "colour" has flat colours. A "wood" mesh must come
    from ``hexahedron``, which is how the grain knows which way the board runs.
    """

    mesh: Mesh
    label: str = ""
    outline: bool = True
    look: str = "paper"

    def __post_init__(self) -> None:
        if self.look not in ("paper", "wood", "colour"):
            raise ValueError(f'look must be "paper", "wood" or "colour", not {self.look!r}.')
