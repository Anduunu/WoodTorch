from __future__ import annotations

from woodtorch_studio import tool_shelf


def _new_state() -> dict:
    return {
        "room": {"width": 2000.0, "depth": 1400.0, "height": 2200.0, "wall": 300.0},
        "shapes": [], "spaces": [], "plan": None,
        "stand": {"middle": 1000.0, "back": 1400.0, "bottom": 0.0, "turn": 0.0},
        **tool_shelf.new_workshop(), "materials": [], "screws": [],
        # The room that the workshop is in. Things in it keep their own places.
        "shop": {"room": {"width": 2600.0, "depth": 1800.0, "height": 2500.0, "wall": 200.0}, "shapes": [], "spaces": [], "shelf": None},
        "ideas": [], "picked": "",  # Rough sketches, and the name of the one to make.
        "refused": [],  # What they said they can't get for this design.
        "only_theirs": False,  # Whether designs may only use wood and screws that they already have.
    }
