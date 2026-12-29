"""Starts the Studio: ``python -m woodtorch_studio``."""

import argparse

from woodtorch_studio.server import run

parser = argparse.ArgumentParser(prog="python -m woodtorch_studio", description="Design something to make from wood.")
parser.add_argument("--folder", help="where to save your work (default: WoodTorch in your home folder)")
parser.add_argument("--workshop", help="where to save your tools (default: the workshop folder in this repo)")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--no-browser", action="store_true", help="don't open the page")
options = parser.parse_args()
run(options.folder, workshop=options.workshop, port=options.port, open_browser=not options.no_browser)
