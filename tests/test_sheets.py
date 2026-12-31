import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["operations", "gradients"])
def test_the_sheet_is_up_to_date(name, monkeypatch):
    # Only the words and numbers, because drawing is slow.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))  # One script uses the other.
    sheet = runpy.run_path(str(ROOT / "scripts" / f"make_{name}_sheet.py"))
    made = sheet["write_sheet"](sheet["run_snippets"]())
    assert made == (ROOT / "docs" / f"{name}.md").read_text(encoding="utf-8"), f"Run python scripts/make_{name}_sheet.py"
