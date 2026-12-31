"""Serves the Studio's page to a browser on the same computer.

It only listens on this computer, and refuses requests from other websites. Putting it
online would need sign-in and a ``Workspace`` for each person, which are planned.
"""

# Don't import woodtorch here or in this folder. It loads PyTorch, which is slow, and the page opens first to say so.
from woodtorch_studio.server.run import run
from woodtorch_studio.server.studio_server import StudioServer
from woodtorch_studio.server.usual_workshop import usual_workshop

__all__ = [
    "StudioServer",
    "run",
    "usual_workshop",
]
