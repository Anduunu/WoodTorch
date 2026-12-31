from pathlib import Path

GUIDE = (Path(__file__).parents[1] / "guide.md").read_text(encoding="utf-8")
