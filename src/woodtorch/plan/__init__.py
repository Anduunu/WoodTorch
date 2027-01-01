"""Builds a project from plain data, such as JSON, so that it can be saved or sent.

Any number may be a formula that uses the plan's named sizes, such as
``"width / 2 - 20"``. Changing one size then changes everything that depends on it.
Angles, including those in formulas, are in degrees.
"""

from woodtorch.plan.build_project import PLAN_FIELDS, build_project
from woodtorch.plan.editing.can_edit import can_edit
from woodtorch.plan.editing.edit_plan import edit_plan
from woodtorch.plan.editing.lists import PLAN_LISTS
from woodtorch.plan.editing.renew_plan import renew_plan
from woodtorch.plan.formulas.evaluate import evaluate
from woodtorch.plan.formulas.functions import FUNCTIONS
from woodtorch.plan.reading.plan_sizes import plan_sizes
from woodtorch.plan.reading.plan_text import plan_text
from woodtorch.plan.reading.read_plan import read_plan

__all__ = [
    "FUNCTIONS",
    "PLAN_FIELDS",
    "PLAN_LISTS",
    "build_project",
    "can_edit",
    "edit_plan",
    "evaluate",
    "plan_sizes",
    "plan_text",
    "read_plan",
    "renew_plan",
]
