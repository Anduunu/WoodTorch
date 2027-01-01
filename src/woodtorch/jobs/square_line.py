from woodtorch.jobs.act import Act


class SquareLine(Act):
    """Draw straight across from a mark."""

    def how(self, kit):
        return [
            (("square", "pencil"), "Hold the square tight against the edge as you draw."),
            (("ruler", "pencil"), "Measure the same distance on both edges, and join the marks with the ruler."),
        ]
