"""Shared by every test. Drawing is by far the slowest part, so pictures are drawn small."""

import pytest

from woodtorch.render import Scene

SHRINK = 4


@pytest.fixture(autouse=True, scope="session")
def small_pictures():
    """Draw every picture with the real code, but with a sixteenth of the pixels."""
    full_size = Scene.svg

    def svg(self, width, height, title, *, margin=34, **options):
        return full_size(self, width // SHRINK, height // SHRINK, title, margin=margin / SHRINK, **options)

    Scene.svg = svg
    yield
    Scene.svg = full_size
