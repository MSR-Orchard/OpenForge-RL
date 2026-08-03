from typing import Any


OPENAI_COMPUTER_ACTIONS = [
    "key",
    "type",
    "mouse_move",
    "left_click",
    "left_click_drag",
    "right_click",
    "middle_click",
    "double_click",
    "triple_click",
    "left_press",
    "left_mouse_down",
    "left_mouse_up",
    "hold_key",
    "key_down",
    "key_up",
    "scroll",
    "hscroll",
    "screenshot",
    "wait",
    "terminate",
    "done",
    "fail",
]


def openai_computer_tool_schema(
    display_width_px: int,
    display_height_px: int,
    coordinate_type: str = "relative",
) -> dict[str, Any]:
    """Return an OpenAI/vLLM-compatible schema for the OSWorld computer tool."""
    if coordinate_type == "relative_1000":
        coordinate_description = (
            "The screenshot maps to a 1000x1000 relative grid: "
            "x=0 is the left edge, x=1000 is the right edge, y=0 is the top edge, and y=1000 is the bottom edge. "
            "Always emit coordinates as integers in [0, 1000], never as decimals or fractions."
        )
    else:
        coordinate_description = (
            "Coordinates should be normalized relative to the screenshot by default: "
            "x=0 is the left edge, x=1 is the right edge, y=0 is the top edge, and y=1 is the bottom edge. "
            f"The backing screenshot size is {display_width_px}x{display_height_px} pixels."
        )
    return {
        "type": "function",
        "function": {
            "name": "computer",
            "description": (
                "Interact with the Ubuntu desktop using mouse, keyboard, "
                "scrolling, screenshots, waiting, and task termination. "
                + coordinate_description
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": OPENAI_COMPUTER_ACTIONS,
                        "description": "The desktop action to perform.",
                    },
                    "coordinate": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": (
                            "[x, y] relative coordinate for mouse_move, clicks, "
                            "mouse down/up, or optional scroll location."
                        ),
                    },
                    "start_coordinate": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": (
                            "[x1, y1] relative starting coordinate for "
                            "left_click_drag."
                        ),
                    },
                    "coordinate2": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": (
                            "[x2, y2] relative destination coordinate for "
                            "left_click_drag. For drag, use start_coordinate as "
                            "the start point and coordinate2 as the end point."
                        ),
                    },
                    "text": {
                        "type": "string",
                        "description": (
                            "Text to type for type actions, or a key/hotkey for key actions "
                            "(for example ctrl+l). Do not use text to describe click targets."
                        ),
                    },
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Key list for key, key_down, key_up, and hold_key actions. "
                            "Also supported as scoped modifiers for click/drag actions, "
                            "and as keys to press after type actions, e.g. ['return']."
                        ),
                    },
                    "scroll_direction": {
                        "type": "string",
                        "enum": ["up", "down", "left", "right"],
                        "description": "Direction for scroll actions.",
                    },
                    "scroll_amount": {
                        "type": "integer",
                        "description": "Mouse-wheel scroll amount. Defaults to 5.",
                    },
                    "pixels": {
                        "type": "integer",
                        "description": "Compatibility alias for scroll_amount.",
                    },
                    "duration": {
                        "type": "number",
                        "description": "Optional movement or wait duration in seconds.",
                    },
                    "time": {
                        "type": "number",
                        "description": "Alternative wait duration in seconds.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["success", "failure"],
                        "description": "Compatibility field for terminate-style actions.",
                    },
                },
                "required": ["action"],
            },
        },
    }
