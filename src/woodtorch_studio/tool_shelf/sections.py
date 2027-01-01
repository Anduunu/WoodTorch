from __future__ import annotations

# How the page groups them when someone says what they have.
SECTIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Benches", "Somewhere to work. Your instructions use the first one that suits each step, or two together.", ("bench",)),
    ("Saws", "For cutting boards to length. Your instructions can't use a band saw yet, but you can keep one in your workshop.", ("saw", "mitre_saw", "machine_saw")),
    ("Clamps", "They stop glued pieces from sliding, and hold wood still on a table. Say how many you "
               "have, because your instructions never use more at once. They use the first kind that fits each joint.", ("clamp",)),
    ("Measuring and marking", "Every cut and screw follows a pencil mark.", ("tape", "pencil", "square", "ruler")),
    ("Drilling and screwing", "Every screw needs a small hole first, so that the wood doesn't split.", ("drill", "bits", "screwdriver")),
    ("Gluing", "Glue is strongest between long, flat faces.", ("glue",)),
    ("Shaping", "For notches and pegs. Few designs need these.", ("chisel", "hammer")),
)
