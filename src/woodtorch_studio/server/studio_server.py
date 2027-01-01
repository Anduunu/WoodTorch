from __future__ import annotations

import sys
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from woodtorch_studio.assistants import Assistant
from woodtorch_studio.server._handler import _Handler

if TYPE_CHECKING:
    from woodtorch_studio.workspace import Workspace


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, workspace: Workspace | None, assistant: Assistant | None = None, port: int = 8765) -> None:
        """Without a workspace, requests wait until ``load`` has opened one."""
        super().__init__(("127.0.0.1", port), _Handler)
        self.workspace, self.assistant = workspace, assistant
        self.steps: list[dict] = []  # What is being loaded, for the page to show.
        self.problem = ""
        self.loaded = threading.Event()
        if workspace is not None:
            self.loaded.set()
        self.port = self.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.transcript: list[dict] = []
        self.talking = threading.Lock()

    def load(self, folder: Path, workshop: Path | None = None, design: Path | None = None) -> None:
        """Load the slow packages and open the saved work, saying how it is going. ``design`` is a
        saved design to open in it."""
        def open_work() -> None:
            workspace = import_module("woodtorch_studio.workspace").Workspace(folder, workshop)
            if design is not None:
                workspace.do("open_design", {"text": design.read_text(encoding="utf-8")})
            self.workspace = workspace

        steps = {
            "PyTorch, for the maths": lambda: import_module("torch"),
            "WoodTorch, for the woodwork": lambda: import_module("woodtorch_studio.workspace"),
            "Your saved work and workshop": open_work,
        }
        self.steps = [{"text": text, "done": False} for text in steps]
        try:
            for step, run_step in zip(self.steps, steps.values()):
                print(f"Loading: {step['text']}...", end=" ", flush=True)
                started = time.perf_counter()
                run_step()
                step["done"] = True
                print(f"done in {time.perf_counter() - started:.0f} s", flush=True)
            print("Ready.", flush=True)
        except ValueError as error:
            self.problem = f"{error}."
        except Exception:
            traceback.print_exc()
            self.problem = "WoodTorch couldn't be loaded. The window that you started it from says why."
        finally:
            if self.problem:
                print(f"\n{self.problem}", flush=True)
            self.loaded.set()
        if self.workspace is not None:
            self.workspace.warm_up()  # The page is already working, so nobody waits for this.

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exception(), ConnectionError):  # Those only mean that a page was closed.
            super().handle_error(request, client_address)
