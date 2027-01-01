def _mm(value: float) -> str:
    """A size as a tape shows it, to the nearest half millimetre."""
    return f"{round(value * 2) / 2:g} mm"
