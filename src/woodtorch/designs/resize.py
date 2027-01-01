from __future__ import annotations

from collections.abc import Mapping

from woodtorch.designs.choices.count_choice import CountChoice
from woodtorch.designs.choices.size_choice import SizeChoice
from woodtorch.designs.design import Design


def resize(design: Design, sizes: Mapping[str, float], changes: Mapping[str, float | None]) -> dict[str, float]:
    """A design's ``sizes`` after some ``changes``, for someone who is changing one thing at a time. ``None`` has a size worked out again.

    The whole design stays as big as it was in the other directions, even if those sizes had been left out. A number of
    something that no longer fits is left out, so that it is worked out again, unless it is one of the changes.
    """
    unknown = [name for name in changes if name not in design.sizes]
    if unknown:
        raise ValueError(f"This design has no size called {unknown[0]!r}. Use: {', '.join(design.sizes)}")
    try:
        before = design.work_out(**sizes).values
    except ValueError:
        whole = {}  # These changes may be to put that right.
    else:
        whole = {choice.name: before[choice.name] for choice in design.choices if isinstance(choice, SizeChoice)}
    after = {name: value for name, value in {**sizes, **whole, **changes}.items() if value is not None}
    counts = [choice.name for choice in design.choices if isinstance(choice, CountChoice) and choice.name in after and choice.name not in changes]
    if counts:
        options = design.work_out(**{name: value for name, value in after.items() if name not in counts}).options
        for name in counts:
            if after[name] not in options[name]:
                del after[name]
    design.work_out(**after)
    return after
