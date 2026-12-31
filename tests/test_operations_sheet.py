import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_operations_sheet_is_up_to_date():
    # Only the words and numbers, because drawing is slow.
    sheet = runpy.run_path(str(ROOT / "scripts" / "make_operations_sheet.py"))
    made = sheet["write_sheet"](sheet["run_snippets"]())
    assert made == (ROOT / "docs" / "operations.md").read_text(encoding="utf-8"), "Run python scripts/make_operations_sheet.py"
