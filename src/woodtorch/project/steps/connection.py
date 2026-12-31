from __future__ import annotations

from dataclasses import dataclass

from woodtorch.connections import Advice, Joint


@dataclass(frozen=True, eq=False)
class Connection:
    """Two named parts joined by glue, screws or both."""

    a: str
    b: str
    joints: tuple[Joint, ...]
    advice: Advice

    @property
    def screws(self) -> tuple[Joint, ...]:
        return tuple(joint for joint in self.joints if joint.kind == "screw")

    @property
    def glued(self) -> bool:
        return any(joint.kind == "glue" for joint in self.joints)
