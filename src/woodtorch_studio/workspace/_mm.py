from __future__ import annotations


def _mm(value: float) -> str:
    return f"{value:.0f} mm" if value >= 1 else "less than 1 mm"
