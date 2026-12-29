"""Serves the Studio's page to a browser on the same computer.

It only listens on this computer, and refuses requests from other websites. Putting it
online would need sign-in and a ``Workspace`` for each person, which are planned.
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from woodtorch import render
from woodtorch_studio import mcp
from woodtorch_studio.assistant import Assistant
from woodtorch_studio.workspace import Workspace

_HERE = Path(__file__).parent
_FILES = {
    "/": (_HERE / "page" / "index.html", "text/html; charset=utf-8"),
    "/studio.css": (_HERE / "page" / "studio.css", "text/css; charset=utf-8"),
    "/studio.js": (_HERE / "page" / "studio.js", "text/javascript; charset=utf-8"),
    "/pencil.js": (_HERE / "page" / "pencil.js", "text/javascript; charset=utf-8"),
    "/caveat.woff": (Path(render.__file__).with_name("fonts") / "caveat.woff", "font/woff"),
}
_PAGE_RULES = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
_BOOKLET_RULES = (
    "default-src 'none'; img-src data:; font-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
)
_MOST_JSON, _MOST_MODEL = 2_000_000, 25_000_000
_LONGEST_MESSAGE = 4000


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, workspace: Workspace, assistant: Assistant | None = None, port: int = 8765) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.workspace, self.assistant = workspace, assistant
        self.port = self.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.transcript: list[dict] = []
        self.talking = threading.Lock()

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

    def do_GET(self) -> None:
        if not self._is_local():
            return
        url, workspace = urlsplit(self.path), self.server.workspace
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if url.path in _FILES:
            path, kind = _FILES[url.path]
            self._send(path.read_bytes(), kind)
        elif url.path == "/api/view":
            self._json(workspace.view())
        elif url.path == "/api/changes":
            after = query.get("after", "")
            self._json({"version": workspace.wait(int(after) if after.isdecimal() else 0, 20)})
        elif url.path == "/api/chat":
            self._json({"ready": self.server.assistant is not None, "said": self.server.transcript, "mcp": f"{self.server.url}/mcp"})
        elif url.path in ("/api/tool-picture", "/api/wood-picture"):
            draw = workspace.tool_picture if url.path == "/api/tool-picture" else workspace.wood_picture
            try:
                self._send(draw(query.get("name", "")), "image/svg+xml")
            except ValueError as error:
                self._refuse(HTTPStatus.NOT_FOUND, str(error))
        elif url.path == "/api/workshop-picture":
            self._send(workspace.workshop_picture(), "image/png")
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
        path, workspace = urlsplit(self.path).path, self.server.workspace
        body = self._body(_MOST_MODEL if path == "/api/model" else _MOST_JSON)
        if body is None:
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
                for kind, text in server.assistant.reply(message, f"{server.url}/mcp"):
                    if kind == "text":
                        said["text"] += text
                    listening = listening and self._line({"kind": kind, "text": text})
            except RuntimeError as error:
                said["text"] += f"\n{error}"
                self._line({"kind": "problem", "text": str(error)})
        finally:
            server.talking.release()

    def _line(self, value: dict) -> bool:
        """Send one line. If the page has gone, carry on, so that the work isn't lost."""
        try:
            self.wfile.write(json.dumps(value).encode() + b"\n")
            self.wfile.flush()
        except OSError:
            return False
        return True


def usual_workshop(folder: Path) -> Path:
    """Where to save someone's tools: in their copy of the WoodTorch repo, if they have one.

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
    tools are saved in ``workshop``, which is a folder in this repo by default.
    """
    folder = Path(folder) if folder is not None else Path.home() / "WoodTorch"
    workshop = Path(workshop) if workshop is not None else usual_workshop(folder)
    server = StudioServer(Workspace(folder, workshop), assistant, port)
    print(f"WoodTorch Studio is at {server.url}\nYour work is saved in {folder}\nYour workshop is saved in {workshop}\nPress Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
