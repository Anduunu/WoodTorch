from __future__ import annotations

from collections.abc import Iterator

from woodtorch_studio.assistants.reply import Reply

_DOING = {
    "describe": "Looking at your room", "draw_picture": "Checking how it looks", "example_design": "Looking at an example",
    "sketch_idea": "Sketching an idea", "save_design": "Working out the design", "edit_design": "Changing the design",
    "add_space": "Marking out your space", "add_shape": "Marking out your space", "move_design": "Moving the design", "add_material": "Adding your wood",
    "add_screws": "Adding your screws", "set_amount": "Updating your workshop", "remove_material": "Updating your workshop",
    "use_only_theirs": "Checking your workshop", "add_tool": "Updating your workshop", "remove_tool": "Updating your workshop",
}


def _read(event: dict) -> Iterator[Reply]:
    if event.get("type") == "content_block_delta" and event["delta"].get("type") == "text_delta":
        yield Reply("text", event["delta"]["text"])
    elif event.get("type") == "content_block_start" and event["content_block"].get("type") == "tool_use":
        # This comes before the AI has written the details, so the page can say what it is doing.
        yield Reply("doing", _DOING.get(event["content_block"]["name"].rpartition("__")[2], "Working"))
