"""OpenWebRL action-history Online-Mind2Web judge — faithful port.

Replicates local_infer/OpenWebRL/openwebrl/reward_browser.py's action-history
judge (JUDGE_SYSTEM_PROMPT_ACTION_HISTORY + JUDGE_USER_PROMPT_ACTION_HISTORY +
compute_judge_reward_actionhistory): VERBATIM prompts, per-screenshot inferred
step-index annotation, the COMPLETE action history, the last-N screenshots, and
the trailing "Your verdict:" turn. Parser checks `NOT SUCCESS` before `SUCCESS`.

Adapted ONLY to this env's plumbing (nothing else changed vs reward_browser):
  * action-history lines come from molmo's per-step action describe() strings
    (a["action_str"]) — the env's `computer_use` action vocabulary;
  * screenshots are read from the saved trajectory PNGs ({step:04d}.png) and
    encoded via the shared encode_image (JPEG); the inferred step index is parsed
    from the PNG filename;
  * judging goes through the env's judge engine (model.generate), not an async
    OpenAI client.

Used by env.OnlineMind2WebMolmoEnv when `reward_mode == "openwebrl_actionhistory"`.

Reference: local_infer/OpenWebRL/openwebrl/reward_browser.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from PIL import Image

from benchmarks.judges.utils import encode_image


# Verbatim: reward_browser.py JUDGE_SYSTEM_PROMPT_ACTION_HISTORY.
SYSTEM_PROMPT = (
    "As an evaluator, you will be presented with four primary components "
    "to assist you in your role:\n\n"
    "1. Web Task Instruction: This is a clear and specific directive provided "
    "in natural language, detailing the online activity to be carried out.\n\n"
    "2. Agent Action History: This is a chronological summary of the agent's "
    "observed actions across steps. Use it to understand what the agent tried "
    "to do, but do not treat it as ground truth if it conflicts with the "
    "screenshots.\n\n"
    "3. Result Screenshots: This is a visual representation of the screen "
    "showing the result or intermediate state of performing a web task. "
    "Each screenshot will be annotated with an inferred step index in text.\n\n"
    "4. Result Response: This is a textual response obtained after the "
    "execution of the web task.\n\n"
    "-- You DO NOT NEED to interact with web pages or perform actions.\n"
    "-- You SHOULD use the screenshots as the strongest evidence about the "
    "actual page state.\n"
    "-- You SHOULD use the action history to judge whether the agent followed "
    "the instruction and whether the final response is supported by what "
    "happened on screen.\n"
    "-- If the action history conflicts with screenshots, trust the screenshots.\n"
    "-- NOTE that the instruction may involve more than one task. Failing to "
    "complete either task should be considered unsuccessful.\n"
    "-- NOTE that the final response may contradict the screenshots; in that "
    "case the screenshots prevail. If the final response contains information "
    "not visible in the screenshots, you may still consider it only if it is "
    "consistent with the screenshots and action history.\n\n"
    "You should first explain your reasoning with explicit reference to the "
    "instruction, action history, screenshots, and final response. Then provide "
    "a definitive verdict as either 'SUCCESS' or 'NOT SUCCESS'."
)

# Verbatim: reward_browser.py JUDGE_USER_PROMPT_ACTION_HISTORY.
USER_PROMPT = (
    "### TASK: {task}\n"
    "### Agent Action History:\n{action_history}\n\n"
    "### Result Response: {answer}\n"
    "### {num} screenshots from the trajectory are attached below with inferred step indices.\n"
)


def _format_action_history(past_actions: list[dict[str, Any]]) -> str:
    """COMPLETE chronological action history, one line per step, action only
    (reward_browser strips <think>, so no thought). molmo's describe() string."""
    lines: list[str] = []
    for i, a in enumerate(past_actions):
        act = (a.get("action_str") or "").strip()
        lines.append(f"Step {i + 1}: action={act}")
    return "\n".join(lines)


def _parse_verdict(text: str) -> int:
    """NOT SUCCESS before SUCCESS, so a negative verdict isn't misread."""
    up = (text or "").upper()
    if "NOT SUCCESS" in up:
        return 0
    if "SUCCESS" in up:
        return 1
    return 0


def _step_index(path: str):
    """Inferred step index from the {step:04d}.png trajectory filename."""
    try:
        return int(Path(path).stem)
    except (ValueError, TypeError):
        return None


async def WebJudge_ActionHistory_eval(
    task: str,
    past_actions: list[dict[str, Any]],
    final_answer: str,
    images_path: list[str],
    model,
    max_imgs: int = 3,
) -> tuple[int, str]:
    """Returns (label in {0,1}, judge_response_text)."""
    # Last-N screenshots (oldest first within the window), as reward_browser does.
    imgs = images_path[-max_imgs:] if (max_imgs and max_imgs > 0) else list(images_path)
    if not imgs:
        return 0, "[error] no screenshots in trajectory"

    user_text = USER_PROMPT.format(
        task=task,
        action_history=_format_action_history(past_actions) or "(none)",
        answer=final_answer or "(no explicit final answer)",
        num=len(imgs),
    )

    # reward_browser._build_user_content_with_step_indices: prompt text, then each
    # screenshot preceded by its inferred step-index label, then "Your verdict:".
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for j, p in enumerate(imgs, start=1):
        step = _step_index(p)
        label = (
            f"Screenshot {j} (inferred step {step})."
            if step is not None
            else f"Screenshot {j}."
        )
        content.append({"type": "text", "text": label})
        b64 = encode_image(Image.open(p))
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
    content.append({"type": "text", "text": "Your verdict:\n"})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    responses = await asyncio.to_thread(model.generate, messages)
    text = responses[0] if responses else ""
    return _parse_verdict(text), text
