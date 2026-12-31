from __future__ import annotations

MOST_AT_ONCE = 2  # Two clamps hold any row of joints, one at each end.


def clamps_needed(joints: int) -> int:
    """Two clamps hold any number of joints in a row, because the wood between them is stiff."""
    return min(MOST_AT_ONCE, joints)
