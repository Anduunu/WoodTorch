from __future__ import annotations

import ntpath
import re
from pathlib import Path

from woodtorch.designs import find_designs
from woodtorch.plan import plan_text, read_plan, renew_plan
from woodtorch_studio import EXAMPLE_DESIGNS
from woodtorch_studio.workspace._save import _save


class _SavedDesigns:
    """Designs that can be loaded: the examples, personal ones that someone saved in ``folder``, and those made to measure.

    Each has a key, which starts with "example/", "personal/" or "measure/". ``plans`` has the first two."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.plans: dict[str, dict] = {f"example/{path.stem}": self._read(path) for path in EXAMPLE_DESIGNS}
        for path in sorted(folder.glob("*.json")):
            try:
                plan = self._read(path)
            except (ValueError, OSError):
                continue  # One damaged file mustn't hide the others, or stop the Studio.
            if isinstance(plan.get("name"), str):
                self.plans[f"personal/{path.stem}"] = plan

    @staticmethod
    def _read(path: Path) -> dict:
        return renew_plan(read_plan(path.read_text(encoding="utf-8")))

    @staticmethod
    def is_personal(key: str) -> bool:
        return key.startswith("personal/")

    def find(self, key: str) -> dict:
        name = key.removeprefix("measure/")
        if name != key and name in find_designs():
            return {"name": find_designs()[name].title, "design": name, "sizes": {}}
        if key not in self.plans:
            raise ValueError("That design isn't in the list any more")
        return self.plans[key]

    def called(self, name: str) -> str | None:
        """The key of the saved design with this name, if there is one."""
        return next((key for key, plan in self.plans.items() if self.is_personal(key) and plan["name"] == name), None)

    def save(self, plan: dict) -> None:
        """Save a design, in place of any with the same name."""
        key = self.called(plan["name"]) or self._new_key(plan["name"])
        _save(self._file(key), plan_text(plan))
        self.plans[key] = plan

    def delete(self, key: str) -> None:
        self.find(key)
        if not self.is_personal(key):
            raise ValueError("Example designs can't be deleted")
        self._file(key).unlink(missing_ok=True)
        del self.plans[key]

    def _file(self, key: str) -> Path:
        return self.folder / f"{key.removeprefix('personal/')}.json"

    def _new_key(self, name: str) -> str:
        """A file name that is easy to recognise. Files that couldn't be read keep theirs too."""
        usual = re.sub(r"[\W_]+", "-", name.lower()).strip("-") or "design"
        if ntpath.isreserved(usual):  # Windows doesn't allow names such as "con". Other computers don't either, so that files can be shared.
            usual = f"design-{usual}"
        keys = (f"personal/{usual}" if n == 1 else f"personal/{usual}-{n}" for n in range(1, 1000))
        return next(key for key in keys if not self._file(key).exists())
