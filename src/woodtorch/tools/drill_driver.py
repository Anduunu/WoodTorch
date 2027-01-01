from woodtorch.tools.drill import Drill


class DrillDriver(Drill):
    """A drill with a clutch and a slow speed, so that it can also put screws in."""

    name = "drill-driver"
    use = "Drill at the fast speed. Drive screws at the slow one, with the clutch set low so that it stops in time."
