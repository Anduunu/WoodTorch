from __future__ import annotations


def _explain(event: dict) -> str:
    said = str(event.get("result") or "")
    if "login" in said.lower() or "api key" in said.lower():
        return "Claude Code isn't signed in. Open a terminal, type claude and sign in, then try again here."
    return f"Claude Code had a problem: {said or 'it did not say what'}"
