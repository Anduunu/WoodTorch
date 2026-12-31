from __future__ import annotations

from woodtorch.guides.methods.glue_method import GlueMethod
from woodtorch.guides.methods.method import Method
from woodtorch.guides.methods.screw_method import ScrewMethod

METHODS: dict[str, type[Method]] = {"glue": GlueMethod, "screw": ScrewMethod}
