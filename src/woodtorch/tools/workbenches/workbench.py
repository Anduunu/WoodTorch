from woodtorch.tools.tool import Tool


class Workbench(Tool):
    """Base class for whatever the work is done on.

    ``top_length`` runs along x and ``top_width`` along y, in millimetres. The
    model's origin is the centre of the top surface.
    """

    top_length: float
    top_width: float
    top_thickness: float
    jaws_open: float = 0.0  # How far its jaws open, to stand wood in. 0 means that it has none.
    kept = "floor"
    max_work_height = 400.0  # Anything taller is awkward to reach on a bench.
    sizes = {
        "top_length": "Length of the top",
        "top_width": "Width of the top",
        "top_thickness": "Thickness of the top",
    }

    @property
    def model_scale(self) -> tuple[float, float, float]:
        # The packaged models match the class's own sizes. Other models are left alone.
        general = type(self)
        if self.cad != general.cad:
            return (1.0, 1.0, 1.0)
        return (self.top_length / general.top_length, self.top_width / general.top_width, 1.0)

    def grips(self, width: float) -> bool:
        """Whether the bench itself can hold a board of this width, without clamps."""
        return False

    def pegs(self, held: float) -> tuple[float, float] | None:
        """How far two pegs are from the end of the bench, so that both grip wood lying over this much of it.

        ``None`` if there is too little wood for two, or the bench has no pegs.
        """
        return None

    def fits(self, length: float, width: float, height: float) -> bool:
        """Whether an assembly can be worked on here, rather than on the floor.

        Flat work may stick out by up to a quarter of the bench at each side.
        """
        if height > self.max_work_height:
            return False
        overhang = 1.5 if height <= 100 else 1.0
        return length <= self.top_length * overhang and width <= self.top_width * overhang
