"""Agent-class monkey-patches applied at import time by run_in_pod.py.

The in-pod runner executes the image-baked OSWorld checkout pinned in the
Dockerfile, not the user's live host checkout. That baked copy still contains
the upstream Kimi/OpenCUA provider wiring and the older max-step guard that
checks for a literal ``computer.terminate`` string instead of the normalized
``DONE`` / ``FAIL`` actions returned by the parser.

Rather than forking those vendored agent files inside the image, patch the
classes at import time so the in-pod path behaves like the locally fixed host
repo:

- redirect Kimi/OpenCUA LLM calls to ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``
- preserve terminal ``DONE`` / ``FAIL`` actions at the step limit
"""
from __future__ import annotations

import functools
import logging
import os
import time

import httpx


def _call_openai_compatible(payload, timeout: int, log: logging.Logger):
    """Send a chat-completions request to the configured OpenAI-compatible API."""
    base = os.environ["OPENAI_BASE_URL"].rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
    }

    for _ in range(20):
        response = httpx.post(
            f"{base}/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
            verify=False,
        )
        if response.status_code != 200:
            log.error("Failed to call LLM: %s", response.text)
            log.error("Retrying...")
            time.sleep(5)
            continue

        data = response.json()
        finish_reason = data["choices"][0].get("finish_reason")
        if finish_reason is not None and finish_reason == "stop":
            return data["choices"][0]["message"]

        log.error("LLM did not finish properly, retrying...")
        time.sleep(5)

    return None


def _terminal_action_from_other_cot(other_cot) -> str | None:
    if not isinstance(other_cot, dict):
        return None

    original_code = str(other_cot.get("original_code") or "").lower()
    if "computer.terminate" not in original_code:
        return None
    if "success" in original_code:
        return "DONE"
    if "failure" in original_code or "fail" in original_code:
        return "FAIL"
    return None


def _patch_normalized_max_step_guard(cls) -> None:
    if getattr(cls, "_openforgerl_max_step_patched", False):
        return

    original_predict = cls.predict

    @functools.wraps(original_predict)
    def predict(self, *args, **kwargs):
        response, actions, other_cot = original_predict(self, *args, **kwargs)
        current_step = len(getattr(self, "actions", []))
        max_steps = getattr(self, "max_steps", None)
        if max_steps is None or current_step < max_steps:
            return response, actions, other_cot

        intended_terminal = _terminal_action_from_other_cot(other_cot)
        normalized_first_action = str(actions[0]).upper() if actions else ""
        if intended_terminal and normalized_first_action != intended_terminal:
            actions = [intended_terminal]
            if isinstance(other_cot, dict):
                other_cot["code"] = intended_terminal
        return response, actions, other_cot

    cls.predict = predict
    cls._openforgerl_max_step_patched = True


def patch_kimi(cls) -> None:
    """Make the pinned Kimi agent follow the host-side local-endpoint behavior."""
    log = logging.getLogger("mm_agents.kimi")

    def call_llm(self, payload, model):
        return _call_openai_compatible(payload, timeout=1200, log=log)

    cls.call_llm = call_llm
    _patch_normalized_max_step_guard(cls)


def patch_opencua(cls) -> None:
    """Make the pinned OpenCUA agent follow the host-side local-endpoint behavior."""
    log = logging.getLogger("mm_agents.opencua")

    def call_llm(self, payload, model):
        message = _call_openai_compatible(payload, timeout=500, log=log)
        if message is None:
            return None
        return message.get("content")

    cls.call_llm = call_llm
    _patch_normalized_max_step_guard(cls)
