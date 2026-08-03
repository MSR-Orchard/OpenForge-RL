"""Parser: Qwen3-VL <tool_call> output -> molmoweb action object.

Coordinate convention: Qwen3-VL emits coords on a 1000x1000 relative grid
(top-left origin, x right, y down). We map to viewport pixels using the
current screenshot dimensions:
    x_px = round(x / 1000 * (W - 1))
    y_px = round(y / 1000 * (H - 1))

Action set: 14 native Qwen `computer_use` actions + 4 web extensions
(`goto`, `go_back`, `new_tab`, `tab_focus`).

The parser keeps cursor state across calls (for `left_click_drag`'s implicit
start point). Coordinates that look already-pixel (>1000 on either axis) fall
through to a clamp instead of erroring, since this happens when the model
ignores the 1000-grid hint early in training.
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

# molmoweb imports (made top-level via PYTHONPATH=/app/env/molmoweb in Dockerfile)
from agent.actions import (
    ALL_ACTIONS,
    BrowserNav,
    Goto,
    KeyboardPress,
    KeyboardType,
    MouseClick,
    MouseDragAndDrop,
    MouseMove,
    Noop,
    ReportInfeasible,
    ScrollAt,
    SendMsgToUser,
)


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FALLBACK_LEN = 1000


def _strip_think(text: str) -> str:
    end = text.rfind("</think>")
    if end == -1:
        return text.strip()
    return text[end + len("</think>"):].strip()


def _find_last_tool_call(text: str) -> str | None:
    matches = list(_TOOL_CALL_RE.finditer(text))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _coord_to_px(
    coord: list, screenshot: np.ndarray, coord_space: str = "qwen"
) -> tuple[float, float]:
    """Map a model-emitted coordinate to viewport pixels.

    coord_space:
      "qwen" -> coords are on a 1000x1000 grid (integers in [0,1000]).
      "kimi" -> coords are normalized floats in [0,1].
    Either way we return clamped float pixels in [0, W-1] x [0, H-1].
    """
    h, w = screenshot.shape[:2] if screenshot is not None else (720, 1280)
    x_raw = float(coord[0])
    y_raw = float(coord[1])

    if coord_space == "kimi":
        # Kimi-2.5 emits normalized floats in [0,1]. Defensive fallback: if the
        # model slipped and emitted a 1000-grid value (>1), rescale by /1000 so
        # the click still lands roughly right instead of pinning to the edge.
        if x_raw > 1.0 or y_raw > 1.0:
            x_raw = x_raw / 1000.0
            y_raw = y_raw / 1000.0
        x_px = round(max(0.0, min(x_raw, 1.0)) * (w - 1), 1)
        y_px = round(max(0.0, min(y_raw, 1.0)) * (h - 1), 1)
        return x_px, y_px

    # Default: Qwen 1000-grid.
    # If the model emitted what looks like absolute pixels (>1000), clamp into
    # viewport directly without the /1000 scaling, so the click still lands
    # somewhere reasonable rather than way past the edge.
    if x_raw > 1000.0 or y_raw > 1000.0:
        x_px = max(0.0, min(x_raw, float(w - 1)))
        y_px = max(0.0, min(y_raw, float(h - 1)))
    else:
        x_px = round(x_raw / 1000.0 * (w - 1), 1)
        y_px = round(y_raw / 1000.0 * (h - 1), 1)
        x_px = max(0.0, min(x_px, float(w - 1)))
        y_px = max(0.0, min(y_px, float(h - 1)))
    return x_px, y_px


def _normalize_keys(keys: Any) -> str | None:
    """Map a Qwen `key` arg (list of names) to a Playwright key string.

    Returns None if the input is unparseable.
    """
    if isinstance(keys, str):
        parts = keys.replace("+", " ").split()
    elif isinstance(keys, (list, tuple)):
        parts = [str(k) for k in keys]
    else:
        return None
    out = []
    for p in parts:
        s = p.strip()
        if not s:
            continue
        low = s.lower()
        if low in ("ctrl", "control", "cmd", "meta", "command", "win", "super"):
            out.append("ControlOrMeta")
        elif low == "shift":
            out.append("Shift")
        elif low == "alt" or low == "option":
            out.append("Alt")
        elif low == "enter" or low == "return":
            out.append("Enter")
        elif low == "esc" or low == "escape":
            out.append("Escape")
        elif low == "space":
            out.append("Space")
        elif low == "tab":
            out.append("Tab")
        elif low == "backspace":
            out.append("Backspace")
        elif low.startswith("arrow"):
            out.append("Arrow" + low[5:].capitalize())
        elif len(s) == 1:
            out.append(s)
        else:
            out.append(s[0].upper() + s[1:])
    if not out:
        return None
    return "+".join(out)


def _build_action(
    name: str,
    args: dict[str, Any],
    screenshot: np.ndarray,
    cursor_xy: tuple[float, float],
    coord_space: str = "qwen",
) -> tuple[ALL_ACTIONS, tuple[float, float]]:
    """Returns (action_obj, new_cursor_xy)."""
    cur_x, cur_y = cursor_xy

    # ---- Click family ----
    if name in ("left_click", "right_click", "middle_click", "double_click", "triple_click"):
        coord = args.get("coordinate") or [args.get("x", 0), args.get("y", 0)]
        x, y = _coord_to_px(coord, screenshot, coord_space)
        button = {
            "left_click": "left",
            "right_click": "right",
            "middle_click": "middle",
            "double_click": "left",
            "triple_click": "left",
        }[name]
        click_type = {
            "left_click": "single",
            "right_click": "single",
            "middle_click": "single",
            "double_click": "double",
            "triple_click": "triple",
        }[name]
        return MouseClick(x=x, y=y, button=button, click_type=click_type), (x, y)

    if name == "mouse_move":
        coord = args.get("coordinate") or [args.get("x", 0), args.get("y", 0)]
        x, y = _coord_to_px(coord, screenshot, coord_space)
        return MouseMove(x=x, y=y), (x, y)

    if name == "left_click_drag":
        coord = args.get("coordinate") or [args.get("x", 0), args.get("y", 0)]
        x, y = _coord_to_px(coord, screenshot, coord_space)
        return (
            MouseDragAndDrop(from_x=cur_x, from_y=cur_y, to_x=x, to_y=y),
            (x, y),
        )

    # ---- Scroll family ----
    # We use ScrollAt (mouse.move(cur_x, cur_y) -> mouse.wheel) rather than plain
    # Scroll so the wheel event lands on whatever container the cursor is over
    # (typically the last clicked panel/list). With plain Scroll the wheel fires
    # wherever the cursor happens to be (viewport center on first turn) which
    # makes scroll a no-op on multi-pane sites like Google Maps when the cursor
    # is on the map rather than the results list.
    if name == "scroll":
        # Qwen: pixels positive=up, negative=down.
        # molmoweb ScrollAt: delta_y positive=down, negative=up. -> flip sign.
        pixels = float(args.get("pixels", 0))
        return (
            ScrollAt(x=cur_x, y=cur_y, delta_x=0.0, delta_y=-pixels),
            (cur_x, cur_y),
        )

    if name == "hscroll":
        # Convention (mirroring scroll): pixels positive=left, negative=right.
        # molmoweb ScrollAt: delta_x positive=right -> flip sign.
        pixels = float(args.get("pixels", 0))
        return (
            ScrollAt(x=cur_x, y=cur_y, delta_x=-pixels, delta_y=0.0),
            (cur_x, cur_y),
        )

    # ---- Keyboard ----
    if name == "type":
        text = str(args.get("text", ""))
        return KeyboardType(text=text), (cur_x, cur_y)

    if name == "key":
        key_str = _normalize_keys(args.get("keys"))
        if not key_str:
            return (
                ReportInfeasible(infeasibility_reason=f"Unparseable keys: {args!r}"),
                (cur_x, cur_y),
            )
        return KeyboardPress(key=key_str), (cur_x, cur_y)

    # ---- Wait ----
    if name == "wait":
        seconds = float(args.get("time", args.get("seconds", 5.0)))
        seconds = max(0.1, min(seconds, 60.0))
        return Noop(noop_reason="wait", seconds=seconds), (cur_x, cur_y)

    # ---- Episode termination ----
    if name == "terminate":
        status = str(args.get("status", "failure"))
        return SendMsgToUser(msg=f"[EXIT] terminate:{status}"), (cur_x, cur_y)

    if name == "answer":
        text = str(args.get("text", ""))
        return SendMsgToUser(msg=f"[ANSWER] {text}"), (cur_x, cur_y)

    # ---- Web extensions (not in Qwen cookbook) ----
    if name == "goto":
        url = str(args.get("url", "")).strip()
        if not url or not re.match(r"^https?://", url):
            return (
                ReportInfeasible(infeasibility_reason=f"goto missing/bad url: {url!r}"),
                (cur_x, cur_y),
            )
        return Goto(url=url), (cur_x, cur_y)

    if name == "go_back":
        return BrowserNav(nav_type="go_back", index=-1), (cur_x, cur_y)

    if name == "new_tab":
        return BrowserNav(nav_type="new_tab", index=-1), (cur_x, cur_y)

    if name == "tab_focus":
        idx = int(args.get("index", 0))
        return BrowserNav(nav_type="tab_focus", index=idx), (cur_x, cur_y)

    return (
        ReportInfeasible(infeasibility_reason=f"Unknown action: {name}"),
        (cur_x, cur_y),
    )


def onlinem2w_molmo_projection(
    action_text: str,
    screenshot: np.ndarray,
    cursor_xy: tuple[float, float],
    coord_space: str = "qwen",
) -> tuple[ALL_ACTIONS, str, int, str, tuple[float, float]]:
    """Parse a Qwen3-VL / Kimi-2.5 response into a molmoweb action object.

    Args:
        action_text: raw text from the model.
        screenshot: current viewport screenshot (H, W, 3) ndarray, used for coord scaling.
        cursor_xy: cursor position from previous step (px), used for left_click_drag origin.
        coord_space: "qwen" (1000-grid ints, default) or "kimi" (normalized [0,1] floats).

    Returns:
    (action_obj, actionable_text, is_valid, parse_error, new_cursor_xy)
    """
    actionable = _strip_think(action_text)
    block = _find_last_tool_call(actionable)

    if block is None:
        fallback = actionable[-_FALLBACK_LEN:]
        return (
            ReportInfeasible(infeasibility_reason="No <tool_call> block found"),
            fallback,
            0,
            "missing_tool_call",
            cursor_xy,
        )

    try:
        payload = json.loads(block)
    except json.JSONDecodeError as exc:
        return (
            ReportInfeasible(infeasibility_reason=f"Invalid JSON in tool_call: {exc}"),
            f"<tool_call>{block}</tool_call>",
            0,
            "bad_json",
            cursor_xy,
        )

    if not isinstance(payload, dict):
        return (
            ReportInfeasible(infeasibility_reason=f"tool_call payload not dict: {type(payload).__name__}"),
            f"<tool_call>{block}</tool_call>",
            0,
            "payload_not_dict",
            cursor_xy,
        )

    if payload.get("name") != "computer_use":
        return (
            ReportInfeasible(infeasibility_reason=f"Unexpected tool name: {payload.get('name')!r}"),
            f"<tool_call>{block}</tool_call>",
            0,
            "wrong_tool_name",
            cursor_xy,
        )

    args = payload.get("arguments") or {}
    if not isinstance(args, dict):
        return (
            ReportInfeasible(infeasibility_reason=f"arguments not dict: {type(args).__name__}"),
            f"<tool_call>{block}</tool_call>",
            0,
            "args_not_dict",
            cursor_xy,
        )

    action_name = args.get("action")
    if not isinstance(action_name, str):
        return (
            ReportInfeasible(infeasibility_reason="missing arguments.action field"),
            f"<tool_call>{block}</tool_call>",
            0,
            "missing_action_field",
            cursor_xy,
        )

    try:
        action_obj, new_cursor = _build_action(action_name, args, screenshot, cursor_xy, coord_space)
    except Exception as exc:
        return (
            ReportInfeasible(infeasibility_reason=f"Build error for {action_name}: {exc}"),
            f"<tool_call>{block}</tool_call>",
            0,
            "build_error",
            cursor_xy,
        )

    if isinstance(action_obj, ReportInfeasible):
        return (
            action_obj,
            f"<tool_call>{block}</tool_call>",
            0,
            "build_infeasible",
            cursor_xy,
        )

    return (
        action_obj,
        f"<tool_call>{block}</tool_call>",
        1,
        "ok",
        new_cursor,
    )
