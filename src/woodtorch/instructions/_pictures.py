from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from html import escape

from woodtorch.render import WHITE, Item, Scene


class _Pictures:
    """Collects pictures to draw, then draws them all at once."""

    def __init__(self) -> None:
        self._jobs: list = []
        self._icons: dict[str, int] = {}
        self._shared: dict[tuple, int] = {}

    def add(self, scene: Scene, width: int, height: int, title: str, **options) -> str:
        """Return a placeholder, to be swapped for the finished picture."""
        self._jobs.append(lambda: scene.svg(width, height, title, **options))
        return f"\0{len(self._jobs) - 1}\0"

    def share(self, scene: Scene, width: int, height: int, title: str) -> str:
        """Like ``add``, but a scene that is shown several times is drawn and stored once."""
        key = id(scene), width, height
        if key not in self._shared:
            self._shared[key] = len(self._jobs)
            self.add(scene, width, height, "")
        index = self._shared[key]
        return f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" aria-label="{escape(title, quote=True)}"><use href="#icon{index}"/></svg>'

    def icon(self, name: str, item: Item) -> str:
        """A small picture, stored once however often it is used."""
        if name not in self._icons:
            self._icons[name] = len(self._jobs)
            self.add(Scene([item]), 108, 72, name, margin=8, background=WHITE, smallest=30)
        index = self._icons[name]
        return f'<svg viewBox="0 0 108 72" width="108" aria-hidden="true"><use href="#icon{index}"/></svg>'

    def fill_in(self, page: str) -> str:
        with ThreadPoolExecutor(4) as pool:
            drawn = list(pool.map(lambda job: job(), self._jobs))
        symbols = "".join(f'<g id="icon{i}">{drawn[i]}</g>' for i in (*self._icons.values(), *self._shared.values()))
        pieces = page.split("\0")
        pieces[1::2] = [drawn[int(index)] for index in pieces[1::2]]
        icons = f'<svg width="0" height="0" style="position:absolute"><defs>{symbols}</defs></svg>'
        return "".join(pieces).replace("<!--icons-->", icons)
