from woodtorch.jobs.act import Act


class SpreadGlue(Act):
    """Put wood glue where ``says`` tells."""

    def how(self, kit):
        return [(("glue",), "Use a thin, even layer, and wipe off what squeezes out.")]
