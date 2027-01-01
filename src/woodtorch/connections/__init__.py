"""Screws and glue, with plain-English advice on whether they suit a joint.

Ratings are workshop rules of thumb for beginners. They are not strength
calculations and never mean that a design is safe.
"""

from woodtorch.connections.advice.advice import Advice
from woodtorch.connections.advice.combine_glue import combine_glue
from woodtorch.connections.advice.combine_glue_and_screws import combine_glue_and_screws
from woodtorch.connections.advice.suitability import Suitability
from woodtorch.connections.glue import Glue
from woodtorch.connections.joint import Joint
from woodtorch.connections.rules_of_thumb import EDGE_DIAMETERS, END_GRAIN_LIMIT, MIN_BITE
from woodtorch.connections.screw import Screw

__all__ = [
    "EDGE_DIAMETERS",
    "END_GRAIN_LIMIT",
    "MIN_BITE",
    "Advice",
    "Glue",
    "Joint",
    "Screw",
    "Suitability",
    "combine_glue",
    "combine_glue_and_screws",
]
