"""WoodTorch Studio: a page for describing your space and designing for it by chatting."""

from pathlib import Path

# Designs that anyone can load. They are shipped with WoodTorch, so personal ones don't belong here.
EXAMPLE_DESIGNS = tuple(sorted(Path(__file__).with_name("example_designs").glob("*.json")))
EXAMPLE = Path(__file__).with_name("example_designs") / "triangular_shelves.json"  # Also shown to AIs.
