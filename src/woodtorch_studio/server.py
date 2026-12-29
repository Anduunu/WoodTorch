"""Serves the Studio's page to a browser on the same computer.

It only listens on this computer, and refuses requests from other websites. Putting it
online would need sign-in and a ``Workspace`` for each person, which are planned.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import webbrowser
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

# Don't import woodtorch here. It loads PyTorch, which is slow, and the page opens first to say so.
from woodtorch_studio import mcp
from woodtorch_studio.assistant import Assistant, Reply

if TYPE_CHECKING:
    from woodtorch_studio.workspace import Workspace

_HERE = Path(__file__).parent
_FILES = {
    "/": (_HERE / "page" / "index.html", "text/html; charset=utf-8"),
    "/studio.css": (_HERE / "page" / "studio.css", "text/css; charset=utf-8"),
    "/studio.js": (_HERE / "page" / "studio.js", "text/javascript; charset=utf-8"),
    "/ideas.js": (_HERE / "page" / "ideas.js", "text/javascript; charset=utf-8"),
    "/pencil.js": (_HERE / "page" / "pencil.js", "text/javascript; charset=utf-8"),
    "/comic-mono.woff": (Path(find_spec("woodtorch").origin).with_name("fonts") / "comic-mono.woff", "font/woff"),
    "/comic-mono-bold.woff": (Path(find_spec("woodtorch").origin).with_name("fonts") / "comic-mono-bold.woff", "font/woff"),
}
_PAGE_RULES = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
_BOOKLET_RULES = (
    "default-src 'none'; img-src data:; font-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
)
_MOST_JSON, _MOST_MODEL = 2_000_000, 25_000_000
_LONGEST_MESSAGE = 4000


def _sizes(query: dict[str, str]) -> dict[str, float | str]:
    return {name: value if name == "wood" else float(value) for name, value in query.items()}


# What can be drawn for the page, from the words after the "?" in its address.
_DRAWN = {
    "/api/tool-picture": ("image/svg+xml", lambda work, query: work.tool_picture(query.get("name", ""))),
    "/api/wood-picture": ("image/svg+xml", lambda work, query: work.board_picture(**_sizes(query))),
    "/api/screw-picture": ("image/svg+xml", lambda work, query: work.screw_picture(**_sizes(query))),
    "/api/mesh": ("application/octet-stream", lambda work, query: work.mesh(query.get("look", ""))),
}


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

    def load(self, folder: Path, workshop: Path | None = None) -> None:
        """Load the slow packages and open the saved work, saying how it is going."""
        def open_work() -> None:
            self.workspace = import_module("woodtorch_studio.workspace").Workspace(folder, workshop)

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


class _Handler(BaseHTTPRequestHandler):
    server: StudioServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def _send(self, body: bytes | str, kind: str, status: int = 200, rules: str = _PAGE_RULES) -> None:
        body = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        for name, value in (
            ("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
            ("Content-Security-Policy", rules), ("X-Content-Type-Options", "nosniff"),
        ):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: object, status: int = 200) -> None:
        self._send(json.dumps(value), "application/json", status)

    def _refuse(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True  # There may be an unread body.
        self._json({"error": message}, status)

    def _is_local(self) -> bool:
        """Stop other websites from using the Studio through the person's browser."""
        origin = self.headers.get("Origin")
        allowed = self.headers.get("Host") in self.server.hosts and (
            origin is None or origin in {f"http://{host}" for host in self.server.hosts}
        )
        if not allowed:
            self._refuse(HTTPStatus.FORBIDDEN, "Open the Studio from its own address")
        return allowed

    def _workspace(self) -> Workspace | None:
        """The person's work, once it has loaded. Refuses the request if it couldn't be."""
        self.server.loaded.wait()
        if self.server.workspace is None:
            self._refuse(HTTPStatus.SERVICE_UNAVAILABLE, self.server.problem)
        return self.server.workspace

    def do_GET(self) -> None:
        if not self._is_local():
            return
        url, server = urlsplit(self.path), self.server
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if url.path in _FILES:
            path, kind = _FILES[url.path]
            self._send(path.read_bytes(), kind)
            return
        if url.path == "/api/loading":
            self._json({"ready": server.workspace is not None and server.loaded.is_set(), "steps": server.steps, "problem": server.problem})
            return
        workspace = self._workspace()
        if workspace is None:
            return
        if url.path == "/api/view":
            self._json(workspace.view())
        elif url.path == "/api/changes":
            after = query.get("after", "")
            self._json({"version": workspace.wait(int(after) if after.isdecimal() else 0, 20)})
        elif url.path == "/api/chat":
            if self.server.assistant is not None:
                self.server.assistant.get_ready(f"{self.server.url}/mcp")
            self._json({"ready": self.server.assistant is not None, "said": self.server.transcript,
                        "about": self.server.assistant.about if self.server.assistant else "", "mcp": f"{self.server.url}/mcp"})
        elif url.path in _DRAWN:
            kind, draw = _DRAWN[url.path]
            try:
                self._send(draw(workspace, query), kind)
            except ValueError as error:
                self._refuse(HTTPStatus.NOT_FOUND, str(error))
        elif url.path == "/instructions" and workspace.booklet:
            self._send(workspace.booklet, "text/html; charset=utf-8", rules=_BOOKLET_RULES)
        else:
            # This includes GET /mcp, which would ask for a stream that isn't needed.
            status = HTTPStatus.METHOD_NOT_ALLOWED if url.path == "/mcp" else HTTPStatus.NOT_FOUND
            self._refuse(status, "There is nothing here")

    def _body(self, most: int) -> bytes | None:
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal():
            self._refuse(HTTPStatus.LENGTH_REQUIRED, "The request has no length")
        elif int(length) > most:
            self._refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"That is too big. The most is {most // 1_000_000} MB")
        else:
            return self.rfile.read(int(length))
        return None

    def do_POST(self) -> None:
        if not self._is_local():
            return
        path = urlsplit(self.path).path
        body = self._body(_MOST_MODEL if path == "/api/model" else _MOST_JSON)
        if body is None:
            return
        workspace = self._workspace()
        if workspace is None:
            return
        try:
            if path == "/api/model":
                self._json({"model": workspace.add_model(body)})
                return
            try:
                data = json.loads(body or b"{}")
            except (ValueError, RecursionError):
                raise ValueError("Expected JSON") from None
            if path == "/mcp":
                answer = mcp.answer(workspace, data)
                if answer is None:
                    self._send(b"", "application/json", HTTPStatus.ACCEPTED)
                else:
                    self._json(answer)
                return
            if not isinstance(data, dict):
                raise ValueError("Expected a set of named values")
            if path == "/api/do":
                workspace.do(str(data.get("name")), data.get("arguments"))
                self._json(workspace.view())
            elif path == "/api/booklet":
                workspace.make_booklet()
                self._json(workspace.view())
            elif path == "/api/chat":
                self._chat(data)
            elif path == "/api/chat/new":
                self._new_chat()
            else:
                self._refuse(HTTPStatus.NOT_FOUND, "There is nothing here")
        except ValueError as error:
            self._json({"error": f"{error}".rstrip(".") + "."}, HTTPStatus.BAD_REQUEST)
        except OSError:
            raise  # The page has gone.
        except Exception:
            traceback.print_exc()
            self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong in WoodTorch. Nothing was changed.")

    def _new_chat(self) -> None:
        if not self.server.talking.acquire(blocking=False):
            raise ValueError("Wait for the helper to finish first")
        try:
            self.server.transcript = []
            if self.server.assistant is not None:
                self.server.assistant.forget()
        finally:
            self.server.talking.release()
        self._json({})

    def _chat(self, data: dict) -> None:
        """Stream the answer as it is written, one JSON object on each line."""
        server, message, selected = self.server, data.get("message"), data.get("selected")
        if server.assistant is None:
            raise ValueError("No AI is connected to this chat yet")
        if not isinstance(message, str) or not 0 < len(message.strip()) <= _LONGEST_MESSAGE:
            raise ValueError(f"Write a message of up to {_LONGEST_MESSAGE} letters")
        if not server.talking.acquire(blocking=False):
            raise ValueError("The helper is still answering your last message")
        try:
            said = {"who": "helper", "text": ""}
            server.transcript += [{"who": "you", "text": message}, said]
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            if isinstance(selected, str) and selected:
                message = f"(They have {selected[:100]!r} selected.)\n{message}"
            listening = True
            try:
                for kind, text in self._answers(message, data.get("making") is True):
                    if kind == "text":
                        said["text"] += text
                    elif said["text"] and not said["text"].endswith("\n"):
                        said["text"] += "\n\n"  # What it says next is a new thought.
                    listening = listening and self._line({"kind": kind, "text": text})
            except RuntimeError as error:
                said["text"] += f"\n{error}"
                self._line({"kind": "problem", "text": str(error)})
        finally:
            server.talking.release()

    def _answers(self, message: str, making: bool) -> Iterator[Reply]:
        """The helper's answer. If a sketch is chosen meanwhile, by button or by message, it goes on to make it."""
        server, url = self.server, f"{self.server.url}/mcp"
        yield from server.assistant.reply(message, url, careful=making)
        picked = server.workspace.picked
        if picked and not making:
            yield Reply("doing", "Working out the design")
            yield from server.assistant.reply(f"Make “{picked}”, the sketch I chose.", url, careful=True)

    def _line(self, value: dict) -> bool:
        """Send one line. If the page has gone, carry on, so that the work isn't lost."""
        try:
            self.wfile.write(json.dumps(value).encode() + b"\n")
            self.wfile.flush()
        except OSError:
            return False
        return True


def usual_workshop(folder: Path) -> Path:
    """Where to save someone's workshop: in their copy of the WoodTorch repo, if they have one.

    Installed packages have no repo, so then it is with the rest of their work.
    """
    repo = _HERE.parents[1]
    return repo / "workshop" if (repo / "pyproject.toml").is_file() else folder


def run(
    folder: str | Path | None = None, *, workshop: str | Path | None = None, assistant: Assistant | None = None, port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the Studio, and keep it going until Ctrl+C.

    Work is saved in ``folder``, which is ``WoodTorch`` in your home folder by default. Your
    tools, wood and screws are saved in ``workshop``, which is a folder in this repo by default.
    """
    folder = Path(folder) if folder is not None else Path.home() / "WoodTorch"
    workshop = Path(workshop) if workshop is not None else usual_workshop(folder)
    server = StudioServer(None, assistant, port)
    print(
        f"WoodTorch Studio is at {server.url}\nYour work is saved in {folder}\nYour workshop is saved in {workshop}\n"
        "Press Ctrl+C to stop.\n", flush=True,
    )
    threading.Thread(target=server.load, args=(folder, workshop), daemon=True).start()
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
