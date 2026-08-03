"""Round-trip tests for Qwen3-VL <tool_call> -> molmoweb action_obj.

The parser must accept any Qwen3-VL native cookbook action plus the four web
extensions (goto/go_back/new_tab/tab_focus) and emit the right Pydantic
action class with the right pixel coordinates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_DIR = REPO_ROOT / "openforgeenvs" / "onlinem2w-molmo"
MOLMOWEB_DIR = ENV_DIR / "molmoweb"
for p in (str(ENV_DIR), str(MOLMOWEB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent.actions import (
    BrowserNav,
    Goto,
    KeyboardPress,
    KeyboardType,
    MouseClick,
    MouseDragAndDrop,
    MouseMove,
    Noop,
    ReportInfeasible,
    Scroll,
    SendMsgToUser,
)
from projection import onlinem2w_molmo_projection


W, H = 1280, 720


def _ss() -> np.ndarray:
    return np.zeros((H, W, 3), dtype=np.uint8)


def _wrap(action: str, args: dict) -> str:
    import json
    payload = {"name": "computer_use", "arguments": {"action": action, **args}}
    return f"<think>plan</think><tool_call>\n{json.dumps(payload)}\n</tool_call>"


def _approx(a: float, b: float, tol: float = 1.0) -> bool:
    return abs(a - b) <= tol


# ----------------------------- click family -----------------------------


@pytest.mark.parametrize("action_name,button,click_type", [
    ("left_click", "left", "single"),
    ("right_click", "right", "single"),
    ("middle_click", "middle", "single"),
    ("double_click", "left", "double"),
    ("triple_click", "left", "triple"),
])
def test_click_family(action_name, button, click_type):
    text = _wrap(action_name, {"coordinate": [500, 500]})
    obj, _, valid, err, cursor = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1, err
    assert isinstance(obj, MouseClick)
    assert obj.button == button
    assert obj.click_type == click_type
    # 500/1000 * (W-1) = 639.5; 500/1000 * (H-1) = 359.5
    assert _approx(obj.x, 639.5)
    assert _approx(obj.y, 359.5)
    assert cursor == (obj.x, obj.y)


def test_mouse_move():
    text = _wrap("mouse_move", {"coordinate": [250, 750]})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, MouseMove)
    assert _approx(obj.x, 319.75)
    assert _approx(obj.y, 539.25)


def test_left_click_drag_uses_cursor():
    text = _wrap("left_click_drag", {"coordinate": [800, 600]})
    obj, _, valid, _, cursor = onlinem2w_molmo_projection(text, _ss(), (100.0, 200.0))
    assert valid == 1
    assert isinstance(obj, MouseDragAndDrop)
    assert obj.from_x == 100.0
    assert obj.from_y == 200.0
    assert _approx(obj.to_x, 1023.2)
    assert _approx(obj.to_y, 431.4)
    assert cursor == (obj.to_x, obj.to_y)


# ----------------------------- scroll -----------------------------


def test_scroll_sign_flipped():
    # Qwen positive=up; Playwright wheel positive=down -> we flip sign.
    text = _wrap("scroll", {"pixels": 300})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Scroll)
    assert obj.delta_x == 0.0
    assert obj.delta_y == -300.0


def test_scroll_down():
    text = _wrap("scroll", {"pixels": -400})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Scroll)
    assert obj.delta_y == 400.0


def test_hscroll_no_flip():
    text = _wrap("hscroll", {"pixels": 150})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Scroll)
    assert obj.delta_x == 150.0
    assert obj.delta_y == 0.0


# ----------------------------- keyboard -----------------------------


def test_type():
    text = _wrap("type", {"text": "hello world"})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, KeyboardType)
    assert obj.text == "hello world"


def test_key_single():
    text = _wrap("key", {"keys": ["Enter"]})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, KeyboardPress)
    assert obj.key == "Enter"


def test_key_combo_ctrl_a():
    text = _wrap("key", {"keys": ["ctrl", "a"]})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, KeyboardPress)
    assert obj.key == "ControlOrMeta+a"


def test_key_combo_cmd_meta_normalized():
    # Both cmd and meta should normalize to ControlOrMeta.
    for k in ("cmd", "meta", "command"):
        text = _wrap("key", {"keys": [k, "c"]})
        obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
        assert valid == 1
        assert obj.key == "ControlOrMeta+c", k


def test_key_arrow():
    text = _wrap("key", {"keys": ["ArrowDown"]})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert obj.key == "ArrowDown"


# ----------------------------- wait -----------------------------


def test_wait():
    text = _wrap("wait", {"time": 7.5})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Noop)
    assert obj.seconds == 7.5
    assert obj.noop_reason == "wait"


def test_wait_clamped():
    text = _wrap("wait", {"time": 999})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert obj.seconds == 60.0


# ----------------------------- termination -----------------------------


def test_terminate_success():
    text = _wrap("terminate", {"status": "success"})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, SendMsgToUser)
    assert "[EXIT]" in obj.msg
    assert "success" in obj.msg


def test_answer():
    text = _wrap("answer", {"text": "$19.99"})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, SendMsgToUser)
    assert obj.msg.startswith("[ANSWER]")
    assert "$19.99" in obj.msg


# ----------------------------- web extensions -----------------------------


def test_goto_valid():
    text = _wrap("goto", {"url": "https://www.amazon.com"})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Goto)
    assert obj.url == "https://www.amazon.com"


def test_goto_missing_protocol_rejected():
    text = _wrap("goto", {"url": "amazon.com"})
    obj, _, valid, err, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 0
    assert isinstance(obj, ReportInfeasible)


def test_go_back():
    text = _wrap("go_back", {})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, BrowserNav)
    assert obj.nav_type == "go_back"


def test_new_tab():
    text = _wrap("new_tab", {})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, BrowserNav)
    assert obj.nav_type == "new_tab"


def test_tab_focus():
    text = _wrap("tab_focus", {"index": 2})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, BrowserNav)
    assert obj.nav_type == "tab_focus"
    assert obj.index == 2


# ----------------------------- error paths -----------------------------


def test_no_tool_call_block():
    obj, _, valid, err, _ = onlinem2w_molmo_projection("just thinking, no tool", _ss(), (0, 0))
    assert valid == 0
    assert err == "missing_tool_call"
    assert isinstance(obj, ReportInfeasible)


def test_bad_json():
    text = "<tool_call>{not json</tool_call>"
    obj, _, valid, err, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 0
    assert err == "bad_json"


def test_wrong_tool_name():
    text = '<tool_call>{"name": "something_else", "arguments": {"action": "left_click"}}</tool_call>'
    obj, _, valid, err, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 0
    assert err == "wrong_tool_name"


def test_missing_action_field():
    text = '<tool_call>{"name": "computer_use", "arguments": {}}</tool_call>'
    obj, _, valid, err, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 0
    assert err == "missing_action_field"


def test_unknown_action_name():
    text = _wrap("teleport", {})
    obj, _, valid, err, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 0
    assert isinstance(obj, ReportInfeasible)


def test_coord_clamped_when_pixel_overflow():
    # Model emitted absolute pixels by mistake; we should clamp into viewport
    # rather than throw or scale via /1000.
    text = _wrap("left_click", {"coordinate": [9999, 9999]})
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert obj.x == float(W - 1)
    assert obj.y == float(H - 1)


def test_take_last_tool_call_when_multiple():
    # If the model emitted two tool_calls, we use the last one (matches Qwen
    # cookbook convention of "the last action wins").
    import json
    a1 = json.dumps({"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [100, 100]}})
    a2 = json.dumps({"name": "computer_use", "arguments": {"action": "scroll", "pixels": -200}})
    text = f"<tool_call>{a1}</tool_call> noise <tool_call>{a2}</tool_call>"
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, Scroll)
    assert obj.delta_y == 200.0


def test_think_block_stripped():
    text = "<think>I will click the button</think>" + _wrap("left_click", {"coordinate": [500, 500]}).split("</think>", 1)[1]
    obj, _, valid, _, _ = onlinem2w_molmo_projection(text, _ss(), (0, 0))
    assert valid == 1
    assert isinstance(obj, MouseClick)
