"""AgentTrek single-call Online-Mind2Web judge (OSU protocol).

One LLM call on (task, interleaved Thought_i/Action_i log, FINAL screenshot)
returning `Status: success|failure`. This is the lenient OM2W protocol the
OpenWebRL paper / FARA use, and it is byte-for-byte aligned with the offline
scorer `examples/inference/score_agenttrek_om2w.py` and the slime RL reward
`local_infer/OpenWebRL/tmp_patch/reward_online_mind2web.py`, so the in-env RL
training reward matches the offline evaluation.

Used by env.OnlineMind2WebMolmoEnv when `reward_mode == "agenttrek"`.

References:
    OSU-NLP-Group/Online-Mind2Web/src/methods/agenttrek_eval.py
    examples/inference/score_agenttrek_om2w.py  (SYSTEM/USER prompt verbatim)
"""
from __future__ import annotations

import asyncio
from typing import Any

from PIL import Image

from benchmarks.judges.utils import encode_image


# ---- Prompts (verbatim from OSU's agenttrek_eval.py) ----------------------
SYSTEM_PROMPT = """You are an expert in evaluating the performance of a web navigation agent. The agent is designed to help a human user navigate a website to complete a task. Given the user's task goal, the agent's trajectory, your goal is to decide whether the agent's execution is successful or not.

*Evaluation Criteria*
Whether the agent's trajectory is effective and corresponding to the goal

*Instructions* 1. Review the agent's actions and reasoning processes step by step.
2. if the agent is stuck in the very first login stage, which means it fails to log into target website at the beginning, that's a failure.
3. Determine if the agent has achieved the task goal based on the trajectory. A task can be considered successful if most trajectory is effective.
4. the agent sometimes can't stop after finishing a task and continue doing repeated actions. these actions may be some failed attempt after a series of correct actions. the task should be regarded as successful if the correct actions are effective and almost reach the goal.
5. if the agent is stuck in the loop at the early stage of the task, which means they don't even get close to the goal before they get stuck in the loop, that's a failure. for example, the agent begin to get stuck before third step.
6. when the task is to change the google account password, it can't be regarded as successful when agent finish at trying to click "manage your account".
7. if there are over 8 correct action in the trajectory, it can be regard as a successful agent.
8. final saving action is not a must. the task is successful if the agent does most things right and just forget to save the change at last.
9. if the original task has 2 subtasks, the agent only complete one of them, that's still a success. e.g. the task is to update name and birthday, but agent only update name, that's fine.
10. if the task is to post a review, the agent can be considered successful when it finish writing the review and reach the step to post it, don't have to click the post button.
11. Since we don't have a printer, some printing related task can be considered successful if the agent reach the step to click print button.
12. if the task is finished at the initial state and the agent do nothing because of it, it should also be regarded as successful.

*IMPORTANT*
1. in the trajectory, an action always follows a corresponding reasoning, which shows the observation and thought of the agent.
2. your response should be contain:
Thoughts: <your thoughts and reasoning process>
Status: "success" or "failure"
"""

USER_PROMPT = """The goal of the task: {task}

Trajectory:
{thoughts_and_actions}

The last snapshot of the web page is shown in the image."""

MAX_THOUGHT_CHARS = 1500
MAX_ACTION_CHARS = 1000


def _format_trajectory(past_actions: list[dict[str, Any]]) -> str:
    """Mirror OSU's `Thought i: ...\\nAction i: ...\\n\\n` formatting.

    `past_actions` are env.OnlineMind2WebMolmoEnv's per-step records, each with
    `thought` (raw <think> text) and `action_str` (action_obj.describe()).
    """
    parts: list[str] = []
    for i, a in enumerate(past_actions):
        t = (a.get("thought") or "").replace("\n\n", " ")[:MAX_THOUGHT_CHARS]
        act = (a.get("action_str") or "").replace("\n\n", " ")[:MAX_ACTION_CHARS]
        parts.append(f"Thought {i + 1}: {t}\nAction {i + 1}: {act}")
    return "\n\n".join(parts)


def _parse_verdict(text: str) -> int:
    """OSU extract_predication: 'success' (case-insensitive) after 'status:'."""
    try:
        return 1 if "success" in text.lower().split("status:", 1)[1] else 0
    except Exception:
        return 0


async def AgentTrek_Online_Mind2Web_eval(
    task: str,
    past_actions: list[dict[str, Any]],
    images_path: list[str],
    model,
) -> tuple[int, str]:
    """Returns (label in {0,1}, judge_response_text)."""
    if not images_path:
        return 0, "[error] no screenshots in trajectory"

    last_b64 = encode_image(Image.open(images_path[-1]))
    user_text = USER_PROMPT.format(
        task=task,
        thoughts_and_actions=_format_trajectory(past_actions),
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{last_b64}",
                        "detail": "high",
                    },
                },
            ],
        },
    ]

    # OpenaiEngine.generate is sync; offload so we don't block the event loop.
    responses = await asyncio.to_thread(model.generate, messages)
    text = responses[0] if responses else ""
    return _parse_verdict(text), text
