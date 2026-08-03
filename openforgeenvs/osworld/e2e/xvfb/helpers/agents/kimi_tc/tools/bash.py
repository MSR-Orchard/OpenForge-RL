from typing import Any


def openai_bash_tool_schema() -> dict[str, Any]:
    """Return an OpenAI/vLLM-compatible schema for a remote bash tool."""
    return {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command in the desktop environment. Use this for "
                "shell inspection, file operations, and command-line workflows "
                "when that is the appropriate way to complete the user's task. "
                "The command runs inside the target computer, not on the host."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command or script to run.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Execution timeout in seconds. Defaults to 30.",
                    },
                    "working_dir": {
                        "type": "string",
                        "description": "Optional working directory inside the desktop environment.",
                    },
                },
                "required": ["command"],
            },
        },
    }
