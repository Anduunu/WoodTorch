from __future__ import annotations


def letter(index: int) -> str:
    repeats, index = divmod(index, 26)
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[index] * (repeats + 1)
