from woodtorch.jobs.act import Act


class Measure(Act):
    """Mark distances that ``says`` gives."""

    def how(self, kit):
        return [(("tape", "pencil"), "")]
