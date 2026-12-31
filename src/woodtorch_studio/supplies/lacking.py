from __future__ import annotations

from collections.abc import Iterable, Mapping

from woodtorch_studio.supplies.matched import Matched


def lacking(matched: Matched, entries: Iterable[Mapping]) -> list[str]:
    """What a design needs beyond the wood and screws that someone already has."""
    have = {entry["name"]: entry["have"] for entry in entries}
    return [one["text"] for one in matched.unlisted] + [
        f"This needs {count} of “{name}”, but there {'is' if have[name] == 1 else 'are'} only {have[name]} in your workshop."
        for name, count in matched.uses.items() if count > have[name]
    ]
