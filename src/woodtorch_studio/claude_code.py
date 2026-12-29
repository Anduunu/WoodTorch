"""Lets the chat use the Claude Code that is already on the person's computer.

It runs in the background with their own sign-in and usage. It can only use the Studio's
tools: not their files, their other connections or the internet.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.request import Request, urlopen

from woodtorch_studio.assistant import Assistant, Reply
from woodtorch_studio.mcp import GUIDE

# Sketches should be quick. Making or changing a design is worth more care, because
# fixing mistakes takes longer than avoiding them.
QUICK = ("haiku", "low")
CAREFUL = ("sonnet", "low")
# What it can't use, as well as anything outside the Studio. A design has to come from a sketch.
_NEVER = ("wait_for_choice", "read_guide")
_NOT_IN_SKETCHES = ("save_design", "edit_design", "move_design", "example_design")
_SKETCH = (
    "(Your job now is to sketch. If they want anything made or changed, sketch it, however small or clear it is. "
    "If they are only asking a question, just answer it. If they say that they want one of the sketches made, use "
    "choose_idea and stop.)\n\n"
)
_MAKE = "(Your job now is to make the sketch that they chose, or the change that they ask for here, and to fix every problem before you stop. Don't sketch.)\n\n"
LONGEST = 600.0  # Seconds before giving up on an answer.

_IN_THE_CHAT = """You are the helper in the chat on the Studio's page. This changes some of the advice below:
- Each message starts with what `describe` would say, if anything has changed. So don't call `describe`.
- Each message says what your job is: to sketch, or to make a sketch that they chose.
- You have the whole guide, so there is no `read_guide`. There is no `wait_for_choice` either. After sketching, stop and say in one short sentence that they can choose one. You will get a message when they do.
- Write plain text without Markdown, in a few short sentences. Don't describe what you are about to do.

"""
_DOING = {
    "describe": "Looking at your room", "draw_picture": "Checking how it looks", "example_design": "Looking at an example",
    "sketch_idea": "Sketching an idea", "save_design": "Working out the design", "edit_design": "Changing the design",
    "add_space": "Marking out your space", "add_shape": "Marking out your space", "move_design": "Moving the design", "add_material": "Adding your wood",
    "add_screws": "Adding your screws", "set_amount": "Updating your workshop", "remove_material": "Updating your workshop",
    "add_tool": "Updating your workshop", "remove_tool": "Updating your workshop",
}


class ClaudeCode(Assistant):
    about = "This uses Claude Code on your computer, so it counts towards your own Claude usage."

    def __init__(self, program: str) -> None:
        self._program = program
        self._session = ""
        self._known = ""  # What it was last told about the room and design.
        # An empty folder, so that it doesn't pick up instructions from someone's project.
        self._folder = tempfile.TemporaryDirectory(prefix="woodtorch-", ignore_cleanup_errors=True)

    @classmethod
    def find(cls) -> ClaudeCode | None:
        """Claude Code, if it is installed."""
        program = shutil.which("claude")
        return cls(program) if program else None

    def forget(self) -> None:
        self._session = self._known = ""

    def _command(self, mcp_url: str, careful: bool) -> list[str]:
        folder = Path(self._folder.name)
        # In files, because Windows can garble long text given to a command.
        (folder / "guide.md").write_text(_IN_THE_CHAT + GUIDE, encoding="utf-8")
        servers = {"mcpServers": {"woodtorch": {"type": "http", "url": mcp_url}}}
        (folder / "servers.json").write_text(json.dumps(servers), encoding="utf-8")
        model, effort = CAREFUL if careful else QUICK
        banned = (*_NEVER, *(("sketch_idea",) if careful else _NOT_IN_SKETCHES))
        return [
            self._program, "--print", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "--model", model, "--effort", effort, "--system-prompt-file", str(folder / "guide.md"),
            "--mcp-config", str(folder / "servers.json"), "--strict-mcp-config", "--setting-sources", "",
            # Nothing but the Studio's own tools, and never ask for permission, as nobody would see it.
            "--tools", "", "--allowedTools", "mcp__woodtorch", "--disallowedTools", ",".join(f"mcp__woodtorch__{tool}" for tool in banned),
            "--permission-mode", "dontAsk", "--disable-slash-commands",
            *(["--resume", self._session] if self._session else []),
        ]

    def _news(self, mcp_url: str) -> str:
        """The room and design, if they have changed. This saves the AI from having to ask."""
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "describe"}}
        request = Request(mcp_url, json.dumps(call).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as answer:
            now = json.load(answer)["result"]["content"][0]["text"]
        if now == self._known:
            return ""
        self._known = now
        return f"(The Studio now: {now})\n\n"

    def reply(self, message: str, mcp_url: str, careful: bool = False) -> Iterator[Reply]:
        try:
            process = subprocess.Popen(
                self._command(mcp_url, careful), cwd=self._folder.name, text=True, encoding="utf-8", errors="replace",
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise RuntimeError(f"Claude Code couldn't be started: {error}") from error
        too_long = threading.Timer(LONGEST, process.kill)
        too_long.daemon = True
        too_long.start()
        finished = False
        try:
            try:
                process.stdin.write(self._news(mcp_url) + (_MAKE if careful else _SKETCH) + message)
                process.stdin.close()
            except OSError:
                pass  # It has already stopped, and may say why below.
            for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "result":
                    finished = True
                    self._session = event.get("session_id") or self._session
                    if event.get("is_error"):
                        raise RuntimeError(_explain(event))
                elif event.get("type") == "stream_event":
                    yield from _read(event["event"])
        finally:
            too_long.cancel()
            if process.poll() is None and not finished:
                process.kill()
            process.stdout.close()
            process.wait()
        if not finished:
            self._known = ""
            raise RuntimeError("Claude Code stopped before it had finished. Try again, or start again with a new chat.")


def _read(event: dict) -> Iterator[Reply]:
    if event.get("type") == "content_block_delta" and event["delta"].get("type") == "text_delta":
        yield Reply("text", event["delta"]["text"])
    elif event.get("type") == "content_block_start" and event["content_block"].get("type") == "tool_use":
        # This comes before the AI has written the details, so the page can say what it is doing.
        yield Reply("doing", _DOING.get(event["content_block"]["name"].rpartition("__")[2], "Working"))


def _explain(event: dict) -> str:
    said = str(event.get("result") or "")
    if "login" in said.lower() or "api key" in said.lower():
        return "Claude Code isn't signed in. Open a terminal, type claude and sign in, then try again here."
    return f"Claude Code had a problem: {said or 'it did not say what'}"
