from dataclasses import dataclass

from woodtorch.jobs.act import Act

_TIMES = {1: "one place", 2: "two places", 3: "three places", 4: "four places"}


@dataclass(frozen=True, eq=False)
class PressTogether(Act):
    """Hold parts tightly together, in this many ``places``. With too few clamps, one place is done at a time."""

    places: int = 2

    def how(self, kit):
        enough = sum(clamp.count for clamp in kit.clamps) >= self.places
        words = f"Clamp in {_TIMES.get(self.places, f'{self.places} places')}, with a scrap of wood under each jaw."
        if not enough:
            words = f"Clamp it with a scrap of wood under each jaw, and do one place at a time: there are {self.places}."
        return [(("clamp",), words)]
