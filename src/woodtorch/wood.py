"""Species of wood."""


class Wood:
    """Base class for all species. Subclasses set a unique ``name``."""

    name: str

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Pine(Wood):
    name = "pine"


class WhiteOak(Wood):
    name = "white oak"


SPECIES = {species.name: species for species in (Pine, WhiteOak)}


def as_wood(wood: Wood | str) -> Wood:
    """Return ``wood`` itself, or the species with that name."""
    if isinstance(wood, Wood):
        return wood
    if wood not in SPECIES:
        raise ValueError(f"Unknown wood {wood!r}. Choose from: {', '.join(SPECIES)}")
    return SPECIES[wood]()
