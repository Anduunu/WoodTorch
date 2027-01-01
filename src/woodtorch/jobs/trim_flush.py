from woodtorch.jobs.act import Act


class TrimFlush(Act):
    """Saw off what stands out, level with the wood round it."""

    def how(self, kit):
        return [(("saw",), "Lay the saw flat on the wood round it, and use short, light strokes.")]
