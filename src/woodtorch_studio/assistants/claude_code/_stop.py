from __future__ import annotations

import subprocess


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    for pipe in (process.stdin, process.stdout):
        try:
            pipe.close()
        except OSError:
            pass  # It stopped before reading everything.
    process.wait()
