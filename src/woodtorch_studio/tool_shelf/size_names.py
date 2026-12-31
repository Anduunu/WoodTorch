from __future__ import annotations

from collections.abc import Mapping

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import KINDS

_KERF = {"kerf": "Width of the cut it makes"}


def size_names(kind: str) -> Mapping[str, str]:
    return {**(_KERF if isinstance(KINDS[kind], t.Saw) else {}), **KINDS[kind].sizes}
