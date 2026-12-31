# Corner numbers for each face, anticlockwise seen from outside. Corners 0-3 are
# on the bottom (z = 0): start and end of the reference edge, then end and start
# of the far edge. Corners 4-7 are directly above them.
_FACES = {
    "bottom": (0, 3, 2, 1),
    "top": (4, 5, 6, 7),
    "reference_edge": (0, 1, 5, 4),
    "far_edge": (3, 7, 6, 2),
    "start": (0, 4, 7, 3),
    "end": (1, 2, 6, 5),
}
_FACE_CORNERS = [list(corners) for corners in _FACES.values()]
