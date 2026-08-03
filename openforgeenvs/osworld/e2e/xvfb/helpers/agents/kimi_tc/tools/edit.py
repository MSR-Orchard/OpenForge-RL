from typing import Any


def openai_text_editor_tool_schema() -> dict[str, Any]:
    """Return an OpenAI/vLLM-compatible schema for a str_replace editor tool."""
    return {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": (
                "View, create, and edit files in the desktop environment using "
                "precise text operations. Paths must be absolute paths inside "
                "the target computer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "enum": [
                            "view",
                            "create",
                            "str_replace",
                            "insert",
                            "undo_edit",
                        ],
                        "description": "The editor operation to perform.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the target file or directory.",
                    },
                    "file_text": {
                        "type": "string",
                        "description": "Full file content for create. Parent directories must already exist.",
                    },
                    "view_range": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": (
                            "Optional 1-indexed [start, end] line range for view. "
                            "Only valid when viewing a file, not a directory. "
                            "Use end=-1 to read through the end of the file."
                        ),
                    },
                    "old_str": {
                        "type": "string",
                        "description": (
                            "Exact literal text to replace for str_replace. "
                            "This is not a regex or pattern."
                        ),
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text for str_replace, or text to insert.",
                    },
                    "insert_line": {
                        "type": "integer",
                        "description": (
                            "Line number after which to insert new_str. Use 0 to "
                            "insert before the first line, or -1 to append to the end."
                        ),
                    },
                },
                "required": ["command", "path"],
            },
        },
    }
