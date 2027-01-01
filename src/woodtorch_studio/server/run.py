from __future__ import annotations

import threading
import webbrowser
from pathlib import Path

from woodtorch_studio.assistants import Assistant
from woodtorch_studio.server.studio_server import StudioServer
from woodtorch_studio.server.usual_workshop import usual_workshop


def run(
    folder: str | Path | None = None, *, workshop: str | Path | None = None, assistant: Assistant | None = None, port: int = 8765,
    open_browser: bool = True, design: str | Path | None = None,
) -> None:
    """Start the Studio, and keep it going until Ctrl+C.

    Work is saved in ``folder``, which is ``WoodTorch`` in your home folder by default. Your
    tools, wood and screws are saved in ``workshop``, which is a folder in this repo by default.
    ``design`` is a saved design to open, which replaces the one you had. Undo brings that back.
    """
    folder = Path(folder) if folder is not None else Path.home() / "WoodTorch"
    workshop = Path(workshop) if workshop is not None else usual_workshop(folder)
    server = StudioServer(None, assistant, port)
    print(
        f"WoodTorch Studio is at {server.url}\nYour work is saved in {folder}\nYour workshop is saved in {workshop}\n"
        "Press Ctrl+C to stop.\n", flush=True,
    )
    threading.Thread(target=server.load, args=(folder, workshop, Path(design) if design is not None else None), daemon=True).start()
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
