"""Unit tests for the OpenWebRL-style gated reward in env.OnlineMind2WebMolmoEnv.

These drive env.step() directly with canned model outputs, using a fake browser
(no Playwright) and a monkeypatched judge (no network), so they isolate the
gating logic: consecutive-format-error -> -1, judge invocation, and the
judge_requires_done gate.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_DIR = REPO_ROOT / "openforgeenvs" / "onlinem2w-molmo"
MW = ENV_DIR / "molmoweb"
for p in (str(REPO_ROOT), str(ENV_DIR), str(MW)):
    if p not in sys.path:
        sys.path.insert(0, p)

from env import OnlineMind2WebMolmoEnv, OnlineMind2WebMolmoEnvConfig  # noqa: E402
from openforgerl.rollout_types import TextResponse  # noqa: E402

W, H = 1280, 720


def _obs() -> dict:
    return {
        "screenshot": np.zeros((H, W, 3), dtype=np.uint8),
        "url": "https://example.com",
        "open_pages_titles": [],
        "active_page_index": [0],
        "last_action_error": "",
    }


class FakeBrowser:
    def __init__(self) -> None:
        self.steps = 0

    def step(self, action_obj):
        self.steps += 1
        return _obs()

    def _get_obs(self):
        return _obs()

    def close(self):
        pass


def _toolcall(action: str, args: dict) -> str:
    payload = {"name": "computer_use", "arguments": {"action": action, **args}}
    return f"<think>plan</think><tool_call>{json.dumps(payload)}</tool_call>"


async def _make_env(**cfg_over) -> OnlineMind2WebMolmoEnv:
    cfg = OnlineMind2WebMolmoEnvConfig(
        task_id="t",
        website="https://example.com",
        task_description="do something",
        trajectory_root="/tmp/onlinem2w_molmo_gated_test",
        **cfg_over,
    )
    e = OnlineMind2WebMolmoEnv(cfg)
    await e.make("0")
    # Bypass real reset()/Playwright: install a fake browser + last obs.
    e._browser = FakeBrowser()
    e._last_obs = _obs()
    e._cursor_xy = (W / 2.0, H / 2.0)
    return e


def _patch_judge(e: OnlineMind2WebMolmoEnv, label: int = 1) -> dict:
    calls = {"n": 0}

    async def fake_eval(reward_mode):
        calls["n"] += 1
        return label, {"predicted_label": label, "judge_response": "Status: success"}

    e._evaluate = fake_eval  # type: ignore[method-assign]
    return calls


def test_consecutive_format_errors_terminate_minus1():
    async def run():
        e = await _make_env(max_consecutive_format_errors=3, max_steps=30)
        calls = _patch_judge(e)
        reward = done = info = None
        for _ in range(3):
            _, reward, done, info = await e.step(TextResponse(text="just thinking, no tool call"))
        assert done is True
        assert reward == -1.0
        assert info["terminate_reason"] == "format_error_failed"
        assert calls["n"] == 0  # judge must be skipped
    asyncio.run(run())


def test_answer_calls_judge_once():
    async def run():
        e = await _make_env(max_steps=30)
        calls = _patch_judge(e, label=1)
        _, reward, done, info = await e.step(
            TextResponse(text=_toolcall("answer", {"text": "42"}))
        )
        assert done is True
        assert reward == 1.0
        assert calls["n"] == 1
        assert info["terminate_reason"] == "answer"
    asyncio.run(run())


def test_judge_requires_done_skips_on_max_steps():
    async def run():
        e = await _make_env(max_steps=1, judge_requires_done=True)
        calls = _patch_judge(e, label=1)
        _, reward, done, info = await e.step(
            TextResponse(text=_toolcall("left_click", {"coordinate": [500, 500]}))
        )
        assert done is True
        assert info["terminate_reason"] == "max_steps"
        assert reward == 0.0
        assert calls["n"] == 0  # judge skipped because no done()
    asyncio.run(run())


def test_default_judges_on_max_steps():
    async def run():
        e = await _make_env(max_steps=1)  # judge_requires_done defaults False
        calls = _patch_judge(e, label=0)
        _, reward, done, info = await e.step(
            TextResponse(text=_toolcall("left_click", {"coordinate": [500, 500]}))
        )
        assert done is True
        assert info["terminate_reason"] == "max_steps"
        assert calls["n"] == 1  # judge runs on max_steps by default
        assert reward == 0.0
    asyncio.run(run())


def test_isolated_format_error_does_not_terminate():
    async def run():
        # One bad parse then a valid action: consecutive counter resets, no -1.
        e = await _make_env(max_consecutive_format_errors=3, max_steps=30)
        _patch_judge(e)
        _, _, done1, _ = await e.step(TextResponse(text="garbage"))
        assert done1 is False
        _, _, done2, _ = await e.step(
            TextResponse(text=_toolcall("left_click", {"coordinate": [10, 10]}))
        )
        assert done2 is False
        assert e._consecutive_format_errors == 0
    asyncio.run(run())


def test_config_validation():
    with pytest.raises(Exception):
        OnlineMind2WebMolmoEnvConfig(
            task_id="t", website="x", task_description="d", reward_mode="bogus"
        )
    with pytest.raises(Exception):
        OnlineMind2WebMolmoEnvConfig(
            task_id="t", website="x", task_description="d", format_gating="bogus"
        )
