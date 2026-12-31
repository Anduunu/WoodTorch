from woodtorch.wood.species import SPECIES
from woodtorch.wood.wood import Wood


def as_wood(wood: Wood | str) -> Wood:
    """Return ``wood`` itself, or the species with that name."""
    if isinstance(wood, Wood):
        return wood
    if wood not in SPECIES:
        raise ValueError(f"Unknown wood {wood!r}. Choose from: {', '.join(SPECIES)}")
    return SPECIES[wood]()
