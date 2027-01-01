from woodtorch.jobs.act import Act


class ByHand(Act):
    """Something that takes no tools, such as laying parts out. Name what it uses up in the task's supplies."""

    def how(self, kit):
        return [((), "")]
