import base64
import json
import logging
import os
import shlex
import time
from typing import Any, Dict, List, Tuple

import httpx

from .tools.bash import openai_bash_tool_schema
from .tools.computer import openai_computer_tool_schema
from .tools.edit import openai_text_editor_tool_schema


logger = logging.getLogger("desktopenv.agent")

INSTRUCTION_TEMPLATE = "# Task Instruction:\n{instruction}\n\nPlease generate the next move according to the screenshot, task instruction and previous steps (if provided).\n"
MAX_TOOL_RESULT_LEN = 16000
TOOL_TRUNCATED_MESSAGE = (
    "\n<response clipped><NOTE>Only part of this tool result is shown. "
    "Use a narrower command or view_range if more detail is needed.</NOTE>"
)
LAST_ACTION_JSON = "/tmp/osworld_synth_last_action.json"
LAST_ACTION_TEXT = "/tmp/osworld_synth_last_action.txt"


class ToolCallLimitError(ValueError):
    """Raised when a response is too large or too broad to execute safely."""


def encode_image(image_content: bytes) -> str:
    return base64.b64encode(image_content).decode("utf-8")


def system_prompt(
    password: str,
    screen_size: tuple[int, int],
    coordinate_type: str = "relative",
    platform: str = "ubuntu",
    enable_bash_tool: bool = True,
    enable_edit_tool: bool = True,
) -> str:
    width, height = screen_size
    if coordinate_type == "relative_1000":
        coordinate_line = (
            "The screenshot maps to a 1000x1000 relative grid: "
            "x=0 is left, x=1000 is right, y=0 is top, y=1000 is bottom. "
            "Always emit coordinates as integers in [0, 1000], never as decimals or fractions."
        )
    else:
        coordinate_line = (
            "Computer coordinates are normalized screenshot coordinates unless otherwise clear: "
            "x=0 is left, x=1 is right, y=0 is top, y=1 is bottom. "
            f"Current screenshot size: {width}x{height}."
        )
    platform_name = "a Windows desktop" if platform.lower().startswith("win") else "an Ubuntu desktop"
    tool_lines = [
        "- `computer`: GUI actions, keyboard/mouse input, scrolling, screenshots, waiting, and done/fail."
    ]
    if enable_bash_tool:
        tool_lines.append("- `bash`: shell commands inside the target computer.")
    if enable_edit_tool:
        tool_lines.append("- `str_replace_editor`: view, create, replace, insert, and undo-edit files by absolute path.")
    tool_text = "\n".join(tool_lines)
    disk_tool_note = (
        "Files edited by bash or `str_replace_editor` are changed on disk immediately. "
        "GUI apps may keep an already-open file in memory and may not reflect external disk edits until reloaded.\n"
        "Bash and editor outputs are returned as tool messages with the next screenshot."
        if enable_bash_tool or enable_edit_tool
        else "Only use the `computer` tool to interact with the desktop."
    )

    return f"""
You are a GUI agent controlling {platform_name}. You receive a task instruction, screenshot, and previous interactions. Complete the task by calling available tools. Computer password: {password}.

For each step, call one or more tools for the next move. Do not write pyautogui code or markdown code blocks.

Tools:
{tool_text}

{coordinate_line}
Use `start_coordinate` and `coordinate2` for `left_click_drag`. Use `key` with `keys` for hotkeys. Use `key_down`/`key_up` or `hold_key` for held modifiers; held keys are released after each response.
The `text` field is literal input for `type` and key names for `key`; it is not a natural-language command field.
{disk_tool_note}
Use `done` only when the task is complete. Use `fail` only when the task is impossible in the current environment.
""".strip()


class KimiTCAgent:
    """Kimi K2.5 using OpenAI/vLLM tool calls for OSWorld computer actions."""

    def __init__(
        self,
        model: str,
        max_steps: int,
        max_image_history_length: int = 3,
        platform: str = "ubuntu",
        max_tokens: int = 4096,
        top_p: float = 0.95,
        temperature: float = 1.0,
        action_space: str = "claude_computer_use",
        observation_type: str = "screenshot",
        screen_size: Tuple[int, int] = (1920, 1080),
        coordinate_type: str = "relative",
        password: str = "osworld-public-evaluation",
        tool_choice: str = "auto",
        **kwargs,
    ):
        assert action_space == "claude_computer_use", "Invalid action space"
        assert observation_type == "screenshot", "Invalid observation type"
        assert model is not None, "Model cannot be None"

        self.model = model
        self.platform = platform
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.coordinate_type = coordinate_type
        self.screen_size = screen_size
        self.max_image_history_length = max_image_history_length
        self.max_steps = max_steps
        self.password = password
        self.tool_choice = tool_choice
        self.env = kwargs.get("env")
        self.controller = kwargs.get("controller") or getattr(self.env, "controller", None)
        self.enable_bash_tool = kwargs.get("enable_bash_tool", True)
        self.enable_edit_tool = kwargs.get("enable_edit_tool", True)
        self.max_tool_calls_per_turn = int(kwargs.get("max_tool_calls_per_turn", 8))
        self.max_tool_call_chars = int(kwargs.get("max_tool_call_chars", 50000))

        self.system_prompt = system_prompt(
            password,
            screen_size,
            self.coordinate_type,
            self.platform,
            self.enable_bash_tool,
            self.enable_edit_tool,
        )
        self.tools = [openai_computer_tool_schema(*screen_size, coordinate_type=self.coordinate_type)]
        if self.enable_bash_tool:
            self.tools.append(openai_bash_tool_schema())
        if self.enable_edit_tool:
            self.tools.append(openai_text_editor_tool_schema())
        self.messages: list[dict[str, Any]] = []
        self.pending_tool_results: list[dict[str, Any]] = []
        self.actions: list[Any] = []
        self.cots: list[dict[str, Any]] = []
        self.editor_history: dict[str, list[str | None]] = {}
        self.held_keys: list[str] = []
        self._clear_last_action_marker()
        return

    def reset(self, _logger=None, **kwargs):
        global logger
        logger = _logger if _logger is not None else logging.getLogger("desktopenv.agent")
        self.messages = []
        self.pending_tool_results = []
        self.actions = []
        self.cots = []
        self.editor_history = {}
        self.held_keys = []
        self._clear_last_action_marker()
        return

    def _clear_last_action_marker(self) -> None:
        for path in (LAST_ACTION_JSON, LAST_ACTION_TEXT):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Failed to remove stale last-action marker: %s", path)
        return

    def _write_last_action_marker(self, response: dict[str, Any], actions: list[Any]) -> None:
        has_tool_calls = bool(response.get("tool_calls"))
        last_action = "NO_TOOL_CALL"
        if has_tool_calls and actions:
            last_action = str(actions[-1])[:2000]

        payload = {
            "last_action": last_action,
            "has_tool_calls": has_tool_calls,
        }
        try:
            with open(LAST_ACTION_JSON, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.write("\n")
            with open(LAST_ACTION_TEXT, "w", encoding="utf-8") as f:
                f.write(last_action)
                f.write("\n")
            self._write_last_action_marker_to_desktop(payload, last_action)
        except OSError:
            logger.exception("Failed to write last-action marker")
        return

    def _write_last_action_marker_to_desktop(self, payload: dict[str, Any], last_action: str) -> None:
        controller = self._get_controller()
        if controller is None or not getattr(controller, "http_server", None):
            return
        command = (
            f"printf %s {shlex.quote(json.dumps(payload, ensure_ascii=False) + chr(10))} "
            f"> {shlex.quote(LAST_ACTION_JSON)} && "
            f"printf %s {shlex.quote(last_action + chr(10))} > {shlex.quote(LAST_ACTION_TEXT)}"
        )
        try:
            result = self._execute_bash_via_execute_endpoint(
                controller.http_server,
                command,
                timeout=5,
                working_dir=None,
            )
        except Exception:
            logger.exception("Failed to write desktop last-action marker")
            return
        if result.get("returncode") not in (0, None):
            logger.warning("Failed to write desktop last-action marker: %s", result)

    def predict(self, instruction: str, obs: Dict, **kwargs) -> Tuple[dict, List[Any], Dict]:
        if "step_idx" in kwargs:
            logger.info(f"========= {self.model} Step {kwargs['step_idx']} =======")
        else:
            logger.info(f"========================== {self.model} ===================================")

        self.held_keys = []

        if not self.messages:
            self.messages.append({"role": "system", "content": self.system_prompt})

        self._append_tool_results()
        self._append_screenshot_message(instruction, obs)
        self._trim_old_images()

        response: dict[str, Any] | None = None
        parsed_actions: list[Any] = []
        info: dict[str, Any] = {}
        marker_actions: list[Any] | None = None

        for attempt in range(5):
            response = self.call_llm(
                {
                    "model": self.model,
                    "messages": self.messages,
                    "tools": self.tools,
                    "tool_choice": self.tool_choice,
                    "parallel_tool_calls": True,
                    "max_tokens": self.max_tokens,
                    "top_p": self.top_p,
                    "temperature": self.temperature if attempt == 0 else max(0.2, self.temperature),
                },
                self.model,
            )
            logger.info(f"Model Output: \n{response}")
            if not isinstance(response, dict) or not response:
                logger.error("LLM returned an invalid response object; retrying...")
                continue
            break
        else:
            return {}, ["DONE"], {
                "action": "LLM API call failed after multiple attempts. Submitting DONE and terminating the task."
            }

        try:
            parsed_actions, info = self._parse_response(response)
        except Exception as e:
            parse_error = f"Error parsing tool calls: {e}"
            logger.error(parse_error)
            marker_actions = ["PARSE_ERROR"]
            self.held_keys = []
            if isinstance(e, ToolCallLimitError):
                self._append_tool_call_limit_feedback(parse_error)
            else:
                self._append_tool_call_error_feedback(response, parse_error)
            parsed_actions = ["WAIT"]
            info = {"action": f"{parse_error}. No desktop action was executed."}
        else:
            self._append_assistant_response(response)
            self.pending_tool_results = info.pop("_tool_results", [])
            marker_actions = parsed_actions

        self.actions.append(info.get("action", parsed_actions[0]))
        self.cots.append(info)

        if len(self.actions) >= self.max_steps and not self._is_terminal(parsed_actions[0]):
            logger.warning(f"Reached maximum steps {self.max_steps}. Forcing termination.")
            self.pending_tool_results = []
            self.held_keys = []
            parsed_actions = ["DONE"]
            marker_actions = parsed_actions
            info["action"] = "Submitting the task because the maximum step limit was reached."

        self._write_last_action_marker(response, marker_actions or parsed_actions)
        logger.info(f"Actions: \n{parsed_actions}")
        return response, parsed_actions, info

    def _append_tool_results(self) -> None:
        for tool_result in self.pending_tool_results:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_result.get("tool_call_id"),
                    "name": tool_result.get("name"),
                    "content": tool_result.get("content") or "",
                }
            )
        self.pending_tool_results = []

    def _append_screenshot_message(self, instruction: str, obs: Dict) -> None:
        text = (
            INSTRUCTION_TEMPLATE.format(instruction=instruction)
            + "Use the available tools to perform the next move.\n"
        )
        if any(message["role"] == "user" for message in self.messages):
            text = (
                "Updated screenshot after the previous action.\n\n"
                + INSTRUCTION_TEMPLATE.format(instruction=instruction)
                + "Use the available tools to perform the next move.\n"
            )

        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{encode_image(obs['screenshot'])}"
                        },
                    },
                    {"type": "text", "text": text},
                ],
            }
        )

    def _trim_old_images(self) -> None:
        image_messages = [
            message
            for message in self.messages
            if message.get("role") == "user"
            and isinstance(message.get("content"), list)
            and any(block.get("type") == "image_url" for block in message["content"])
        ]
        for message in image_messages[:-self.max_image_history_length]:
            message["content"] = [
                block
                for block in message["content"]
                if not (isinstance(block, dict) and block.get("type") == "image_url")
            ]
            message["content"].insert(0, {"type": "text", "text": "[Older screenshot omitted]"})

    def _append_assistant_response(self, response: dict[str, Any]) -> None:
        message = {
            "role": "assistant",
            "content": response.get("content") or "",
        }
        if response.get("tool_calls"):
            message["tool_calls"] = response["tool_calls"]
        self.messages.append(message)

    def _append_tool_call_error_feedback(self, response: dict[str, Any], error: str) -> None:
        """Tell the model a malformed tool call did nothing, preserving chat semantics."""
        self._append_assistant_response(response)
        content = f"{error}. No desktop action was executed. Please try again."
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            self.messages.append({"role": "user", "content": content})
            return
        for tool_call in tool_calls:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "name": self._tool_name(tool_call),
                    "content": content,
                }
            )

    def _append_tool_call_limit_feedback(self, error: str) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": (
                    f"{error}. No desktop action was executed. Please retry with "
                    f"at most {self.max_tool_calls_per_turn} tool calls and no more "
                    f"than {self.max_tool_call_chars} total tool-call characters."
                ),
            }
        )

    def _parse_response(self, response: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            content = str(response.get("content") or "")
            if "[INFEASIBLE]" in content:
                return ["FAIL"], {"action": content}
            raise ValueError(f"response did not contain tool_calls: {content}")
        self._validate_tool_call_limits(tool_calls)

        call_specs = []
        for tool_call in tool_calls:
            tool_name = self._tool_name(tool_call)
            tool_input = self._tool_arguments(tool_call)
            if tool_name not in {"computer", "bash", "str_replace_editor"}:
                raise ValueError(f"unsupported tool call: {tool_name}")
            call_specs.append((tool_call, tool_name, tool_input))

        actions = []
        parsed_calls = []
        tool_results = []
        for tool_call, tool_name, tool_input in call_specs:
            if tool_name == "computer":
                action = self.parse_actions_from_tool_call({"input": tool_input})
                actions.append(action)
                tool_output = "Success"
            elif tool_name == "bash":
                tool_output = self._run_bash_tool(tool_input)
            elif tool_name == "str_replace_editor":
                tool_output = self._run_editor_tool(tool_input)

            parsed_calls.append(
                {
                    "tool": tool_name,
                    "input": tool_input,
                    "result": self._truncate(tool_output, 1000)
                    if tool_name != "computer"
                    else "queued for desktop execution",
                }
            )
            tool_results.append(self._tool_result_message(tool_call, tool_output))

        if not actions:
            actions = ["WAIT"]

        cleanup = self._release_held_keys_command()
        if cleanup:
            terminal_idx = next(
                (idx for idx, action in enumerate(actions) if self._is_terminal(action)),
                None,
            )
            if terminal_idx is None:
                actions.append(cleanup)
            else:
                actions.insert(terminal_idx, cleanup)

        return actions, {
            "action": json.dumps(parsed_calls, ensure_ascii=False),
            "tool_calls": tool_calls,
            "content": response.get("content") or "",
            "_tool_results": tool_results,
        }

    def _validate_tool_call_limits(self, tool_calls: list[dict[str, Any]]) -> None:
        if len(tool_calls) > self.max_tool_calls_per_turn:
            raise ToolCallLimitError(
                f"response contained {len(tool_calls)} tool calls, exceeding "
                f"max_tool_calls_per_turn={self.max_tool_calls_per_turn}"
            )
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False)
        if len(tool_calls_json) > self.max_tool_call_chars:
            raise ToolCallLimitError(
                f"tool calls were {len(tool_calls_json)} chars, exceeding "
                f"max_tool_call_chars={self.max_tool_call_chars}"
            )

    def _tool_result_message(self, tool_call: dict[str, Any], content: str) -> dict[str, Any]:
        return {
            "tool_call_id": tool_call.get("id"),
            "name": self._tool_name(tool_call),
            "content": self._truncate(content),
        }

    def _get_controller(self):
        if self.controller is not None:
            return self.controller
        if self.env is not None and getattr(self.env, "controller", None) is not None:
            self.controller = self.env.controller
            return self.controller
        return None

    def _run_bash_tool(self, args: dict[str, Any]) -> str:
        controller = self._get_controller()
        if controller is None or not getattr(controller, "http_server", None):
            return "Error: bash tool is unavailable because no desktop controller is attached."

        command = args.get("command") or args.get("script")
        if not isinstance(command, str) or not command:
            return "Error: command is required for bash."

        timeout = int(self._number(args.get("timeout"), 30))
        timeout = max(1, min(timeout, 110))
        working_dir = args.get("working_dir")
        if working_dir is not None and not isinstance(working_dir, str):
            return "Error: working_dir must be a string when provided."

        try:
            result = self._execute_bash_via_execute_endpoint(
                controller.http_server,
                command,
                timeout,
                working_dir,
            )
        except Exception as exc:
            return f"Error running bash command: {exc}"
        return self._format_command_result(result, default_name="bash")

    def _execute_bash_via_execute_endpoint(
        self,
        http_server: str,
        command: str,
        timeout: int,
        working_dir: str | None,
    ) -> dict[str, Any]:
        shell_command = self._bash_shell_command(command, timeout, working_dir)
        with httpx.Client(timeout=timeout + 15) as client:
            response = client.post(
                f"{http_server}/execute",
                json={"command": shell_command, "shell": True},
            )
        if response.status_code != 200:
            return {
                "status": "error",
                "output": "",
                "error": response.text,
                "returncode": -1,
            }
        try:
            result = response.json()
        except json.JSONDecodeError:
            return {
                "status": "error",
                "output": response.text,
                "error": "Failed to parse /execute response as JSON.",
                "returncode": -1,
            }
        self._normalize_shell_status(result)
        return result

    def _normalize_shell_status(self, result: dict[str, Any]) -> None:
        returncode = result.get("returncode", result.get("return_code"))
        try:
            rc = int(returncode)
        except (TypeError, ValueError):
            return
        result["status"] = "success" if rc == 0 else "error"

    def _bash_shell_command(self, command: str, timeout: int, working_dir: str | None) -> str:
        bash_command = f"timeout --kill-after=5s {timeout}s /bin/bash -lc {shlex.quote(command)}"
        if working_dir:
            return f"cd -- {self._shell_path(working_dir)} && {bash_command}"
        return bash_command

    def _shell_path(self, path: str) -> str:
        if path == "~":
            return "$HOME"
        if path.startswith("~/"):
            return "$HOME/" + shlex.quote(path[2:])
        return shlex.quote(path)

    def _run_editor_tool(self, args: dict[str, Any]) -> str:
        controller = self._get_controller()
        if controller is None or not hasattr(controller, "run_python_script"):
            return "Error: str_replace_editor is unavailable because no desktop controller is attached."

        command = args.get("command")
        path = args.get("path")
        if not isinstance(command, str) or not command:
            return "Error: command is required for str_replace_editor."
        if not isinstance(path, str) or not path:
            return "Error: path is required for str_replace_editor."

        if command == "undo_edit":
            return self._undo_editor_edit(path)

        script = self._editor_script(args)
        try:
            result = controller.run_python_script(script)
        except Exception as exc:
            return f"Error running str_replace_editor command: {exc}"

        data = self._parse_editor_result(result)
        if data is None:
            return self._format_command_result(result, default_name="str_replace_editor")

        if data.get("ok") and data.get("changed"):
            self.editor_history.setdefault(path, []).append(data.get("old_text"))

        if not data.get("ok"):
            return f"Error: {data.get('error') or 'editor command failed'}"
        return str(data.get("output") or "Editor command completed successfully.")

    def _undo_editor_edit(self, path: str) -> str:
        history = self.editor_history.get(path) or []
        if not history:
            return f"Error: No edit history found for {path}."

        old_text = history[-1]
        script = self._editor_restore_script(path, old_text)
        controller = self._get_controller()
        try:
            result = controller.run_python_script(script)
        except Exception as exc:
            return f"Error undoing edit: {exc}"

        data = self._parse_editor_result(result)
        if data is None:
            return self._format_command_result(result, default_name="str_replace_editor")
        if not data.get("ok"):
            return f"Error: {data.get('error') or 'undo_edit failed'}"
        history.pop()
        return str(data.get("output") or f"Last edit to {path} undone successfully.")

    def _parse_editor_result(self, result: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(result, dict):
            return None
        text = str(result.get("output") or result.get("message") or "")
        marker = "__KIMI_EDITOR_RESULT__"
        idx = text.rfind(marker)
        if idx == -1:
            return None
        payload = text[idx + len(marker):].strip().splitlines()[0]
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return None

    def _format_command_result(self, result: dict[str, Any] | None, default_name: str) -> str:
        if not isinstance(result, dict):
            return f"Error: {default_name} did not return a result."
        status = result.get("status", "unknown")
        returncode = result.get("returncode", result.get("return_code", "unknown"))
        output = result.get("output")
        message = result.get("message")
        error = result.get("error")
        parts = [f"status={status} returncode={returncode}"]
        if output:
            parts.append(f"stdout:\n{output}")
        elif message:
            parts.append(f"message:\n{message}")
        if error:
            parts.append(f"stderr:\n{error}")
        return "\n".join(parts)

    def _editor_script(self, args: dict[str, Any]) -> str:
        payload = json.dumps(args, ensure_ascii=False)
        return f"""
import json
import os
import time
from pathlib import Path

MARKER = "__KIMI_EDITOR_RESULT__"
MAX_RESPONSE_LEN = {MAX_TOOL_RESULT_LEN}
TRUNCATED_MESSAGE = {TOOL_TRUNCATED_MESSAGE!r}
payload = json.loads({payload!r})

def truncate(content, limit=MAX_RESPONSE_LEN):
    if content is None:
        return ""
    content = str(content)
    if limit and len(content) > limit:
        return content[:limit] + TRUNCATED_MESSAGE
    return content

def emit(**data):
    print(MARKER + json.dumps(data, ensure_ascii=False))
    raise SystemExit(0)

def fail(message):
    emit(ok=False, error=message, output="")

def relative_age(seconds):
    seconds = max(0, int(round(seconds)))
    if seconds < 2:
        return "just now"
    units = [
        ("year", 365 * 24 * 60 * 60),
        ("month", 30 * 24 * 60 * 60),
        ("day", 24 * 60 * 60),
        ("hour", 60 * 60),
        ("minute", 60),
        ("second", 1),
    ]
    for name, size in units:
        if seconds >= size:
            value = seconds // size
            suffix = "" if value == 1 else "s"
            return str(value) + " " + name + suffix + " ago"
    return "just now"

def mtime_line(path):
    try:
        mtime = path.stat().st_mtime
        age = relative_age(time.time() - mtime)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(mtime))
    except OSError:
        return "Last modified: unavailable\\n"
    return "Last modified: " + age + " (" + stamp + ")\\n"

def make_output(file_content, descriptor, init_line=1, expand_tabs=True):
    file_content = truncate(file_content)
    if expand_tabs:
        file_content = file_content.expandtabs()
    numbered = "\\n".join(
        f"{{idx + init_line:6}}\\t{{line}}"
        for idx, line in enumerate(file_content.split("\\n"))
    )
    return f"Here's the result of running `cat -n` on {{descriptor}}:\\n" + numbered + "\\n"

def list_dir(path):
    rows = []
    base_depth = len(path.parts)
    for root, dirs, files in os.walk(path):
        root_path = Path(root)
        depth = len(root_path.parts) - base_depth
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        files = sorted(f for f in files if not f.startswith("."))
        if depth > 2:
            dirs[:] = []
            continue
        if depth <= 2:
            rows.append(str(root_path))
            for name in files:
                rows.append(str(root_path / name))
    return "Here's the files and directories up to 2 levels deep in " + str(path) + ", excluding hidden items:\\n" + "\\n".join(rows) + "\\n"

command = payload.get("command")
path_value = payload.get("path")
if not isinstance(path_value, str) or not path_value:
    fail("Parameter `path` is required.")
path = Path(path_value)
if not path.is_absolute():
    fail(f"The path {{path}} is not an absolute path, it should start with `/`.")

allowed = {{"view", "create", "str_replace", "insert"}}
if command not in allowed:
    fail(f"Unrecognized command {{command}}. Allowed commands: {{sorted(allowed)}}")

if not path.exists() and command != "create":
    fail(f"The path {{path}} does not exist. Please provide a valid path.")
if path.exists() and command == "create":
    fail(f"File already exists at: {{path}}. Cannot overwrite files using command `create`.")
if path.is_dir() and command != "view":
    fail(f"The path {{path}} is a directory and only the `view` command can be used on directories.")

try:
    if command == "view":
        view_range = payload.get("view_range")
        if path.is_dir():
            if view_range:
                fail("The `view_range` parameter is not allowed when `path` points to a directory.")
            emit(ok=True, output=mtime_line(path) + truncate(list_dir(path)), changed=False)

        file_content = path.read_text()
        init_line = 1
        if view_range:
            if (
                not isinstance(view_range, list)
                or len(view_range) != 2
                or not all(isinstance(i, int) for i in view_range)
            ):
                fail("Invalid `view_range`. It should be a list of two integers.")
            file_lines = file_content.split("\\n")
            n_lines_file = len(file_lines)
            init_line, final_line = view_range
            if init_line < 1 or init_line > n_lines_file:
                fail(f"Invalid `view_range`: {{view_range}}. Its first element should be within [1, {{n_lines_file}}].")
            if final_line != -1 and final_line > n_lines_file:
                fail(f"Invalid `view_range`: {{view_range}}. Its second element should be <= {{n_lines_file}}.")
            if final_line != -1 and final_line < init_line:
                fail(f"Invalid `view_range`: {{view_range}}. Its second element should be >= its first element.")
            if final_line == -1:
                file_content = "\\n".join(file_lines[init_line - 1:])
            else:
                file_content = "\\n".join(file_lines[init_line - 1:final_line])
        emit(ok=True, output=mtime_line(path) + make_output(file_content, str(path), init_line), changed=False)

    if command == "create":
        file_text = payload.get("file_text")
        if file_text is None:
            fail("Parameter `file_text` is required for command: create")
        path.write_text(str(file_text))
        emit(ok=True, output=f"File created successfully at: {{path}}\\n" + mtime_line(path), changed=True, old_text=None)

    old_text = path.read_text()
    if command == "str_replace":
        old_str = payload.get("old_str")
        if old_str is None:
            fail("Parameter `old_str` is required for command: str_replace")
        new_str = payload.get("new_str")
        new_str = "" if new_str is None else str(new_str)
        file_content = old_text.expandtabs()
        old_str = str(old_str).expandtabs()
        new_str = new_str.expandtabs()
        occurrences = file_content.count(old_str)
        if occurrences == 0:
            fail(f"No replacement was performed, old_str `{{old_str}}` did not appear verbatim in {{path}}.")
        if occurrences > 1:
            lines = [
                idx + 1
                for idx, line in enumerate(file_content.split("\\n"))
                if old_str in line
            ]
            fail(f"No replacement was performed. Multiple occurrences of old_str `{{old_str}}` in lines {{lines}}. Please ensure it is unique.")
        new_file_content = file_content.replace(old_str, new_str)
        path.write_text(new_file_content)
        replacement_line = file_content.split(old_str)[0].count("\\n")
        snippet_lines = new_file_content.split("\\n")
        start_line = max(0, replacement_line - 4)
        end_line = replacement_line + 4 + new_str.count("\\n")
        snippet = "\\n".join(snippet_lines[start_line:end_line + 1])
        output = (
            f"The file {{path}} has been edited.\\n"
            + mtime_line(path)
            + make_output(snippet, f"a snippet of {{path}}", start_line + 1)
        )
        emit(ok=True, output=output, changed=True, old_text=old_text)

    if command == "insert":
        insert_line = payload.get("insert_line")
        new_str = payload.get("new_str")
        if insert_line is None:
            fail("Parameter `insert_line` is required for command: insert")
        if new_str is None:
            fail("Parameter `new_str` is required for command: insert")
        if not isinstance(insert_line, int):
            fail("Parameter `insert_line` must be an integer.")
        file_lines = old_text.expandtabs().split("\\n")
        n_lines_file = len(file_lines)
        if insert_line == -1:
            insert_line = n_lines_file
        if insert_line < 0 or insert_line > n_lines_file:
            fail(f"Invalid `insert_line` parameter: {{insert_line}}. It should be -1 or within [0, {{n_lines_file}}].")
        new_str = str(new_str).expandtabs()
        new_str_lines = new_str.split("\\n")
        new_file_lines = file_lines[:insert_line] + new_str_lines + file_lines[insert_line:]
        path.write_text("\\n".join(new_file_lines))
        snippet_lines = (
            file_lines[max(0, insert_line - 4):insert_line]
            + new_str_lines
            + file_lines[insert_line:insert_line + 4]
        )
        snippet = "\\n".join(snippet_lines)
        output = (
            f"The file {{path}} has been edited.\\n"
            + mtime_line(path)
            + make_output(snippet, "a snippet of the edited file", max(1, insert_line - 4 + 1))
        )
        emit(ok=True, output=output, changed=True, old_text=old_text)

except Exception as exc:
    fail(f"Ran into {{type(exc).__name__}}: {{exc}}")
"""

    def _editor_restore_script(self, path: str, old_text: str | None) -> str:
        payload = json.dumps({"path": path, "old_text": old_text}, ensure_ascii=False)
        return f"""
import json
import time
from pathlib import Path

MARKER = "__KIMI_EDITOR_RESULT__"
payload = json.loads({payload!r})
path = Path(payload["path"])
old_text = payload.get("old_text")

def emit(**data):
    print(MARKER + json.dumps(data, ensure_ascii=False))
    raise SystemExit(0)

def relative_age(seconds):
    seconds = max(0, int(round(seconds)))
    if seconds < 2:
        return "just now"
    units = [
        ("year", 365 * 24 * 60 * 60),
        ("month", 30 * 24 * 60 * 60),
        ("day", 24 * 60 * 60),
        ("hour", 60 * 60),
        ("minute", 60),
        ("second", 1),
    ]
    for name, size in units:
        if seconds >= size:
            value = seconds // size
            suffix = "" if value == 1 else "s"
            return str(value) + " " + name + suffix + " ago"
    return "just now"

def mtime_line(path):
    try:
        mtime = path.stat().st_mtime
        age = relative_age(time.time() - mtime)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(mtime))
    except OSError:
        return "Last modified: unavailable\\n"
    return "Last modified: " + age + " (" + stamp + ")\\n"

try:
    if old_text is None:
        if path.exists():
            path.unlink()
        emit(ok=True, output=f"Created file removed successfully: {{path}}\\nFile removed from disk.", changed=True)
    path.write_text(old_text)
    emit(ok=True, output=f"Last edit to {{path}} undone successfully.\\n" + mtime_line(path), changed=True)
except Exception as exc:
    emit(ok=False, error=f"Ran into {{type(exc).__name__}}: {{exc}}", output="")
"""

    def _truncate(self, content: Any, limit: int = MAX_TOOL_RESULT_LEN) -> str:
        text = "" if content is None else str(content)
        if limit and len(text) > limit:
            return text[:limit] + TOOL_TRUNCATED_MESSAGE
        return text

    def parse_actions_from_tool_call(self, tool_call: dict[str, Any]) -> Any:
        args = tool_call["input"]
        action = str(args.get("action") or "").strip()
        action = {
            "click": "left_click",
            "drag": "left_click_drag",
            "terminate": "done" if args.get("status") != "failure" else "fail",
            "left click": "left_click",
            "right click": "right_click",
        }.get(action, action)

        text = args.get("text")
        duration = args.get("duration") or args.get("time")

        if action == "done":
            return "DONE"
        if action == "fail":
            return "FAIL"
        if action == "wait":
            seconds = self._number(duration, default=1.0)
            return f"time.sleep({seconds})\n"
        if action == "screenshot":
            return "pyautogui.sleep(0.1)\n"
        if action in ("hold_key", "key_down"):
            keys = self._keys_from_args(args, required=True)
            return self._key_down_command(keys)
        if action == "key_up":
            keys = self._keys_from_args(args, required=True)
            return self._key_up_command(keys)

        if action == "left_click_drag":
            if "coordinate" in args:
                raise ValueError(
                    "coordinate is not supported for left_click_drag; use "
                    "start_coordinate for the drag start and coordinate2 for "
                    "the drag destination"
                )
            drag_start = self._coordinate(args.get("start_coordinate"))
            drag_end = self._coordinate(args.get("coordinate2"))
            if drag_start is None:
                raise ValueError("start_coordinate is required for left_click_drag")
            if drag_end is None:
                raise ValueError("coordinate2 is required for left_click_drag")
            if isinstance(text, str) and text:
                raise ValueError("text is not supported for left_click_drag; use keys for modifiers")
            modifier_keys = self._keys_from_args(args, required=False)
            sx, sy = drag_start
            x, y = drag_end
            command = ""
            command += self._key_down_command(modifier_keys, track=False)
            command += f"pyautogui.moveTo({sx}, {sy}, duration={self._number(duration, 0.5)})\n"
            command += f"pyautogui.dragTo({x}, {y}, duration={self._number(duration, 0.5)})\n"
            command += self._key_up_command(modifier_keys, track=False)
            return command

        if "coordinate2" in args:
            raise ValueError("coordinate2 is only supported for left_click_drag")
        if "start_coordinate" in args:
            raise ValueError("start_coordinate is only supported for left_click_drag")
        coordinate = self._coordinate(args.get("coordinate"))

        if action == "left_mouse_down":
            if coordinate is None:
                return "pyautogui.mouseDown()\n"
            x, y = coordinate
            return f"pyautogui.mouseDown({x}, {y})\n"
        if action == "left_mouse_up":
            if coordinate is None:
                return "pyautogui.mouseUp()\n"
            x, y = coordinate
            return f"pyautogui.mouseUp({x}, {y})\n"

        if action == "mouse_move":
            if coordinate is None:
                raise ValueError("coordinate is required for mouse_move")
            x, y = coordinate
            return f"pyautogui.moveTo({x}, {y}, duration={self._number(duration, 0.5)})\n"

        if action == "key":
            keys = self._keys_from_args(args, required=True, text=text)
            return self._key_command(keys)

        if action == "type":
            if not isinstance(text, str):
                raise ValueError("text is required for type")
            keys = self._keys_from_args(args, required=False)
            return self._type_command(text) + self._key_command(keys)

        if action in ("left_click", "right_click", "double_click", "middle_click", "triple_click", "left_press"):
            if isinstance(text, str) and text:
                raise ValueError(f"text is not supported for {action}; use keys for modifiers")
            modifier_keys = self._keys_from_args(args, required=False)
            return self._click_command(action, coordinate, modifier_keys)

        if action in ("scroll", "hscroll"):
            return self._scroll_command(action, args, coordinate)

        raise ValueError(f"Invalid action: {action}")

    def _click_command(self, action: str, coordinate: tuple[int, int] | None, modifier_keys: list[str]) -> str:
        command = ""
        command += self._key_down_command(modifier_keys, track=False)

        function_name = {
            "left_click": "click",
            "right_click": "rightClick",
            "double_click": "doubleClick",
            "middle_click": "middleClick",
            "triple_click": "tripleClick",
            "left_press": "left_press",
        }[action]
        if action == "left_press" and coordinate is None:
            command += "pyautogui.mouseDown()\ntime.sleep(1)\npyautogui.mouseUp()\n"
        elif action == "left_press":
            x, y = coordinate
            command += f"pyautogui.mouseDown({x}, {y})\ntime.sleep(1)\npyautogui.mouseUp({x}, {y})\n"
        elif coordinate is None:
            command += f"pyautogui.{function_name}()\n"
        else:
            x, y = coordinate
            command += f"pyautogui.{function_name}({x}, {y})\n"

        command += self._key_up_command(modifier_keys, track=False)
        return command

    def _scroll_command(self, action: str, args: dict[str, Any], coordinate: tuple[int, int] | None) -> str:
        amount = args.get("scroll_amount", args.get("pixels", 5))
        amount = int(self._number(amount, 5))
        direction = args.get("scroll_direction")
        if action == "hscroll":
            if direction not in ("left", "right"):
                direction = "right" if amount > 0 else "left"
        if direction in ("down", "left"):
            amount = -abs(amount)
        else:
            amount = abs(amount)

        function_name = "hscroll" if direction in ("left", "right") else "scroll"
        if coordinate is None:
            return f"pyautogui.{function_name}({amount})\n"
        x, y = coordinate
        return f"pyautogui.{function_name}({amount}, {x}, {y})\n"

    def _key_command(self, keys: list[str]) -> str:
        command = ""
        for key in keys:
            command += f"pyautogui.keyDown('{key}')\n"
        for key in reversed(keys):
            command += f"pyautogui.keyUp('{key}')\n"
        return command

    def _key_down_command(self, keys: list[str], track: bool = True) -> str:
        command = ""
        for key in keys:
            command += f"pyautogui.keyDown('{key}')\n"
            if track and key not in self.held_keys:
                self.held_keys.append(key)
        return command

    def _key_up_command(self, keys: list[str], track: bool = True) -> str:
        command = ""
        for key in reversed(keys):
            command += f"pyautogui.keyUp('{key}')\n"
            if track and key in self.held_keys:
                self.held_keys.remove(key)
        return command

    def _release_held_keys_command(self) -> str:
        command = ""
        while self.held_keys:
            key = self.held_keys.pop()
            command += f"pyautogui.keyUp('{key}')\n"
        return command

    def _keys_from_args(self, args: dict[str, Any], required: bool, text: Any = None) -> list[str]:
        keys_value = args.get("keys")
        if isinstance(keys_value, list) and keys_value:
            keys_text = "+".join(str(key) for key in keys_value)
        elif text is not None:
            keys_text = text
        else:
            keys_text = ""
        if isinstance(keys_text, str) and keys_text.strip().lower().startswith("release "):
            raise ValueError("use key_up with keys to release held keys")
        keys = self._split_keys(keys_text)
        if required and not keys:
            raise ValueError("keys or text is required for key actions")
        return keys

    def _normalize_key(self, key: str) -> str:
        key_conversion = {
            "page_down": "pagedown",
            "page_up": "pageup",
            "super_l": "win",
            "super": "win",
            "command": "win",
            "escape": "esc",
            "return": "enter",
        }
        key = key.strip().lower()
        return key_conversion.get(key, key)

    def _type_command(self, text: str) -> str:
        command = ""
        for char in text:
            if char == "\n":
                command += "pyautogui.press('enter')\n"
            elif char == "\t":
                command += "pyautogui.press('tab')\n"
            elif char == "'":
                command += 'pyautogui.press("\\\'")\n'
            elif char == "\\":
                command += "pyautogui.press('\\\\')\n"
            elif char == '"':
                command += "pyautogui.press('\"')\n"
            else:
                command += f"pyautogui.press({json.dumps(char)})\n"
        return command

    def _coordinate(self, value: Any) -> tuple[int, int] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            value = [value.get("x"), value.get("y")]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{value} must be a coordinate pair")
        width, height = self.screen_size
        x = self._coordinate_value(value[0], width)
        y = self._coordinate_value(value[1], height)
        return x, y

    def _coordinate_value(self, value: Any, max_value: int) -> int:
        number = float(value)
        if self.coordinate_type == "relative" and 0 <= number <= 1:
            return int(round(number * max_value))
        if self.coordinate_type == "relative_1000":
            # qwen3.5-style 0-1000 grid: divide by 999 so 999 maps to the edge.
            return int(round(number / 999 * max_value))
        return int(round(number))

    def _split_keys(self, text: Any) -> list[str]:
        if not isinstance(text, str) or not text:
            return []
        return [self._normalize_key(key) for key in text.split("+") if key.strip()]

    def _number(self, value: Any, default: float) -> float:
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _tool_name(self, tool_call: dict[str, Any]) -> str:
        return str((tool_call.get("function") or {}).get("name") or tool_call.get("name") or "")

    def _tool_arguments(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        raw_args = (tool_call.get("function") or {}).get("arguments", {})
        if isinstance(raw_args, str):
            return json.loads(raw_args or "{}")
        if isinstance(raw_args, dict):
            return raw_args
        raise ValueError(f"unsupported tool arguments: {raw_args!r}")

    def _is_terminal(self, action: Any) -> bool:
        return str(action).upper() in {"DONE", "FAIL"}

    def call_llm(self, payload: dict[str, Any], model: str) -> dict[str, Any] | None:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        }
        base = os.environ["OPENAI_BASE_URL"].rstrip("/")

        for _ in range(20):
            response = httpx.post(
                f"{base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=1200,
                verify=False,
            )
            if response.status_code != 200:
                logger.error("Failed to call LLM: " + response.text)
                logger.error("Retrying...")
                time.sleep(5)
                continue

            try:
                data = response.json()
            except ValueError:
                logger.error("LLM returned non-JSON response: " + response.text[:2000])
                logger.error("Retrying...")
                time.sleep(5)
                continue

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                logger.error(
                    "LLM response missing non-empty choices; "
                    f"status={response.status_code}, body={json.dumps(data, ensure_ascii=False)[:4000]}"
                )
                logger.error("Retrying...")
                time.sleep(5)
                continue

            choice = choices[0]
            return choice["message"]

        return None
