_INCH = 25.4

# A 1x2 isn't 1 by 2 inches: that is its size before it is planed smooth. These are the
# usual sizes of dry softwood in the US, in inches. They differ elsewhere.
_PLANED = {1: 0.75, 2: 1.5, 3: 2.5, 4: 3.5, 6: 5.5, 8: 7.25, 10: 9.25, 12: 11.25}
COMMON = {
    f"{thick}x{wide}": {"thickness": round(_PLANED[thick] * _INCH, 2), "width": round(_PLANED[wide] * _INCH, 2)}
    for thick, wide in ((1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (1, 10), (1, 12), (2, 2), (2, 3), (2, 4), (2, 6))
}
# Common sizes of wood screw, as thickness and length in millimetres.
COMMON_SCREWS = ((3.5, 25), (4, 30), (4, 40), (4, 50), (5, 50), (5, 60), (5, 70), (5, 80))
