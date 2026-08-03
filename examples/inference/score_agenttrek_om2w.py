#!/usr/bin/env python3
"""AgentTrek-protocol Online-Mind2Web scorer for onlinem2w-molmo rollout dirs.

Self-contained port of local_infer/score_agenttrek_orchard.py. Given a rollout
dir produced by openforgeenvs/onlinem2w-molmo (the openforgerl layout:
``<run>/repeat_*/<gid>/{result.json, trajectory.pkl}``), it re-judges every task
with the OM2W *official* AgentTrek protocol the OpenWebRL paper / FARA use:
a SINGLE o4-mini call on the interleaved Thought_i/Action_i log + the final
screenshot, returning ``Status: success|failure`` (lenient). This is more
faithful to the paper than the stricter per-image WebJudge.

Run from the repo root (so ``import openforgerl`` resolves), e.g. via
``examples/inference/run_score_agenttrek_om2w.sh <run_dir>``.

  python examples/inference/score_agenttrek_om2w.py <run_dir> [<run_dir> ...] \
      --eval-model o4-mini --eval-base-url <url> --eval-api-key <key>
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import pickle
import re
import sys

import backoff
from openai import APIConnectionError, APIError, OpenAI, RateLimitError

# openforgerl lives at the repo root; allow running as a bare script too.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import openforgerl  # noqa: E402,F401  (needed to unpickle Trajectory)

# Keep the judge prompt well under o4-mini's 200k ctx (image ~1-2k tok).
MAX_THOUGHT_CHARS = 1500
MAX_TRAJ_CHARS = 120000

# ---- AgentTrek prompts (verbatim from OSU agenttrek_eval.py) ----------------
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


# ---- trajectory.pkl extraction ---------------------------------------------
def _msg_content(io, key):
    ei = io[key]
    return ei["messages"] if isinstance(ei, dict) and "messages" in ei else ei


def _thought_action(io):
    """One (thought, action) per io_pair; handles kimi (reasoning_content) and
    qwen (inline) response shapes."""
    msg = io["engine_output"].choices[0].message
    content = (msg.content or "")
    reasoning = (getattr(msg, "reasoning_content", "") or "").strip()
    text_out = io.get("text_output", "") or ""

    calls = re.findall(r"<tool_call>(.*?)</tool_call>", content, re.S) \
        or re.findall(r"<tool_call>(.*?)</tool_call>", text_out, re.S)
    parts = []
    for c in calls:
        c = c.strip()
        try:
            o = json.loads(c)
            args = o.get("arguments", o.get("args", {})) or {}
            kv = ", ".join(f"{k}={v!r}" for k, v in args.items()) if isinstance(args, dict) else str(args)
            parts.append(f"{o.get('name', '?')}({kv})")
        except Exception:
            parts.append(c)
    action = "; ".join(parts) if parts else "(no parseable action)"

    if reasoning:
        thought = reasoning
    else:
        m = re.search(r"<think>(.*?)</think>", content, re.S)
        thought = m.group(1).strip() if m else re.sub(
            r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()
    return thought.replace("\n\n", " ")[:MAX_THOUGHT_CHARS], action.replace("\n\n", " ")[:1000]


def _final_image(traj):
    """Last screenshot the agent saw (data URI), scanning io_pairs from the end."""
    for io in reversed(traj.io_pairs):
        imgs = []
        for m in _msg_content(io, "engine_input"):
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        imgs.append(part["image_url"]["url"])
        if imgs:
            return imgs[-1]
    return None


def _build_messages(intent, traj):
    parts = []
    for i, io in enumerate(traj.io_pairs):
        t, a = _thought_action(io)
        parts.append(f"Thought {i + 1}: {t}\nAction {i + 1}: {a}")
    traj_text = "\n\n".join(parts)
    if len(traj_text) > MAX_TRAJ_CHARS:   # keep head + tail (final steps most relevant)
        head, tail = MAX_TRAJ_CHARS // 3, MAX_TRAJ_CHARS - MAX_TRAJ_CHARS // 3
        traj_text = traj_text[:head] + "\n\n...[trajectory truncated]...\n\n" + traj_text[-tail:]
    img = _final_image(traj)
    if not img:
        return None
    text = USER_PROMPT.format(task=intent, thoughts_and_actions=traj_text)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": img, "detail": "high"}},
        ]},
    ]


# ---- judge (mirrors webjudge_engine.OpenaiEngine.generate) ------------------
@backoff.on_exception(backoff.expo, (APIError, RateLimitError, APIConnectionError),
                      max_tries=8, max_time=180)
def _judge(client, model, messages):
    resp = client.chat.completions.create(
        model=model, messages=messages, max_completion_tokens=2048,
    )
    return (resp.choices[0].message.content or "") if resp.choices else ""


def _score_task(task_dir, client, model):
    rj = json.load(open(os.path.join(task_dir, "result.json")))
    mc = rj.get("make_config", {})
    intent = mc.get("task_description", "")
    tid = mc.get("task_id") or os.path.basename(task_dir)
    old = bool(rj.get("success", False))
    try:
        traj = pickle.load(open(os.path.join(task_dir, "trajectory.pkl"), "rb"))
        messages = _build_messages(intent, traj)
        if messages is None:
            return {"task_id": tid, "label": 0, "old_webjudge": old, "judge": "no final image"}
        text = _judge(client, model, messages) or ""
        try:
            label = 1 if "success" in text.lower().split("status:")[1] else 0
        except Exception:
            label = 0
        return {"task_id": tid, "label": label, "old_webjudge": old, "judge": text}
    except Exception as e:
        return {"task_id": tid, "label": 0, "old_webjudge": old, "judge": f"ERROR: {e!r}"}


def score_dir(run_dir, client, model, concurrency, limit=0):
    task_dirs = [os.path.dirname(p) for p in glob.glob(os.path.join(run_dir, "repeat_*", "*", "result.json"))]
    task_dirs = sorted(d for d in task_dirs if os.path.exists(os.path.join(d, "trajectory.pkl")))
    if limit:
        task_dirs = task_dirs[:limit]
    n = len(task_dirs)
    print(f"\n### {os.path.basename(run_dir.rstrip('/'))}  ({n} tasks)")
    results = []
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_score_task, d, client, model): d for d in task_dirs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == n:
                print(f"  {i}/{n}  agenttrek_succ={sum(x['label'] for x in results)}")
    with open(os.path.join(run_dir, "agenttrek_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    succ = sum(r["label"] for r in results)
    old = sum(1 for r in results if r["old_webjudge"])
    summary = {
        "run_dir": run_dir, "n": n,
        "agenttrek_success": succ, "agenttrek_sr_pct": round(succ / n * 100, 2) if n else 0,
        "webjudge_success": old, "webjudge_sr_pct": round(old / n * 100, 2) if n else 0,
    }
    json.dump(summary, open(os.path.join(run_dir, "agenttrek_summary.json"), "w"), indent=2)
    print(f"  -> AgentTrek {summary['agenttrek_sr_pct']}%  (vs WebJudge {summary['webjudge_sr_pct']}%)  "
          f"[{os.path.join(run_dir, 'agenttrek_results.jsonl')}]")
    return summary


def main():
    ap = argparse.ArgumentParser(description="AgentTrek OM2W scorer for onlinem2w-molmo rollout dirs")
    ap.add_argument("run_dirs", nargs="+", help="rollout dir(s) with repeat_*/<gid>/{result.json,trajectory.pkl}")
    ap.add_argument("--eval-model", default=os.getenv("ONLINEM2W_EVAL_MODEL", "o4-mini"))
    ap.add_argument("--eval-base-url", default=os.getenv("ONLINEM2W_EVAL_BASE_URL", ""))
    ap.add_argument("--eval-api-key", default=os.getenv("ONLINEM2W_EVAL_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only first N tasks per dir")
    a = ap.parse_args()

    kw = {"api_key": a.eval_api_key}
    if a.eval_base_url:
        kw["base_url"] = a.eval_base_url
    client = OpenAI(**kw)

    summaries = [score_dir(d, client, a.eval_model, a.concurrency, a.limit) for d in a.run_dirs]
    print("\n======== AgentTrek summary ========")
    for s in summaries:
        print(f"  {s['agenttrek_sr_pct']:5.1f}%  (WebJudge {s['webjudge_sr_pct']:5.1f}%)  n={s['n']}  "
              f"{os.path.basename(s['run_dir'].rstrip('/'))}")


if __name__ == "__main__":
    main()
