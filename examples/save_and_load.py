"""A shoe rack that is loaded from a file, changed, saved and loaded again.

Run it from the repo folder:

    python examples/save_and_load.py

It loads the Studio's example shoe rack, saves a wider one to output/wide_shoe_rack.json, and
writes a booklet for that to output/wide_shoe_rack.html. To see either file in the Studio,
with your own workshop, press "Load design" there.

A saved design is only data. Its named sizes are much like the inputs of a function, because
formulas work out everything else from them, but loading one never runs any code.

This shows the software, not a tested design. Don't rely on it to hold weight.
"""

from pathlib import Path

from woodtorch import QuickClamp, Toolbox, build_project, missing_tools, plan_text, read_plan, save_instructions

SAVED = Path(__file__).parents[1] / "src" / "woodtorch_studio" / "example_designs" / "shoe_rack.json"


def load(path, toolbox=None):
    """Make a saved design with someone's own tools."""
    return build_project(read_plan(path.read_text(encoding="utf-8")), toolbox=toolbox)


def save_wider(path, width=750):
    """Save a copy of the shoe rack with another width. Nothing else needs to be changed."""
    plan = read_plan(SAVED.read_text(encoding="utf-8"))
    plan["name"] = "Wide shoe rack"
    plan["sizes"]["width"] = width
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan_text(plan), encoding="utf-8")


if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "output"
    save_wider(output / "wide_shoe_rack.json")
    print(f"Design saved to {output / 'wide_shoe_rack.json'}")

    # The file doesn't say which tools to use, so the same design suits any workshop.
    project = load(output / "wide_shoe_rack.json", Toolbox(clamp=QuickClamp(opens=300, count=4)))
    for missing in missing_tools(project):
        print(missing)
    print(f"Instructions saved to {save_instructions(project, output / 'wide_shoe_rack.html')}")
