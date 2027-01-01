from woodtorch.jobs.act import Act


class TapIn(Act):
    """Knock something home, such as a peg."""

    def how(self, kit):
        return [(("hammer",), "Tap it in with the hammer.")]
