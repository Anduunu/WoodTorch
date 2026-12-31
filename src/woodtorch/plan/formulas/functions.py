import torch

FUNCTIONS = {
    "sin": lambda a: torch.sin(torch.deg2rad(a)),
    "cos": lambda a: torch.cos(torch.deg2rad(a)),
    "tan": lambda a: torch.tan(torch.deg2rad(a)),
    "asin": lambda v: torch.rad2deg(torch.asin(v)),
    "acos": lambda v: torch.rad2deg(torch.acos(v)),
    "atan2": lambda rise, run: torch.rad2deg(torch.atan2(rise, run)),
    "hypot": torch.hypot, "sqrt": torch.sqrt, "abs": torch.abs, "min": torch.minimum, "max": torch.maximum,
}
