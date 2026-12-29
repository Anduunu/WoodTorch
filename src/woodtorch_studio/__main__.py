"""Starts the Studio: ``python -m woodtorch_studio``."""

import argparse

from woodtorch_studio.claude_code import ClaudeCode
from woodtorch_studio.server import run

parser = argparse.ArgumentParser(prog="python -m woodtorch_studio", description="Design something to make from wood.")
parser.add_argument("--folder", help="where to save your work (default: WoodTorch in your home folder)")
parser.add_argument("--workshop", help="where to save your tools (default: the workshop folder in this repo)")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--no-browser", action="store_true", help="don't open the page")
parser.add_argument("--no-ai", action="store_true", help="don't use Claude Code for the chat, even if it is installed")
options = parser.parse_args()
assistant = None if options.no_ai else ClaudeCode.find()
run(
    options.folder, workshop=options.workshop, assistant=assistant, port=options.port,
    open_browser=not options.no_browser,
)
