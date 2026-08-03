#!/usr/bin/env python3
"""WebVoyager OFFICIAL scorer for onlinem2w-molmo rollout dirs.

Replicates the canonical WebVoyager `auto_eval` protocol (MinorJerry / FARA),
which the OpenWebRL paper uses as its WebVoyager official score:
GPT-4o judge, ONE multimodal call per task on (task instruction + the agent's
final Result Response + the last-k screenshots), parsed to a final
SUCCESS / FAILURE verdict (later verdict wins). This is a SEPARATE, post-hoc
eval — it does NOT use the in-env reward from inference.

Faithful to local_infer/OpenWebRL/openwebrl/judge_official/webvoyager_eval.py +
openwebrl/score_official.py::_judge_webvoyager:
  * prompt is byte-for-byte the canonical WebVoyager system/user prompt
  * answer = final answer, or a fallback line if the agent gave none
  * verdict: up.rfind("SUCCESS") > up.rfind("FAILURE")
  * OFFICIAL success rate denominator = the FULL task file (595); tasks with no
    (or unjudgeable) trajectory count as failures. Also reports SR w/o aborted
    (succ / judged).

Reads the openforgerl rollout layout: <run>/repeat_*/<gid>/{result.json,trajectory.pkl}.
Run from the repo root (so `import openforgerl` resolves), e.g.:
  bash examples/inference/run_score_webvoyager_official.sh <run_dir>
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

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import openforgerl  # noqa: E402,F401  (needed to unpickle Trajectory)

# ---- Canonical WebVoyager auto_eval prompts (verbatim from MinorJerry / FARA) ----
SYSTEM_MSG = """As an evaluator, you will be presented with three primary components to assist you in your role:

1. Web Task Instruction: This is a clear and specific directive provided in natural language, detailing the online activity to be carried out. These requirements may include conducting searches, verifying information, comparing prices, checking availability, or any other action relevant to the specified web service (such as Amazon, Apple, ArXiv, BBC News, Booking etc).

2. Result Screenshots: This is a visual representation of the screen showing the result or intermediate state of performing a web task. It serves as visual proof of the actions taken in response to the instruction.

3. Result Response: This is a textual response obtained after the execution of the web task. It serves as textual result in response to the instruction.

-- You DO NOT NEED to interact with web pages or perform actions such as booking flights or conducting searches on websites.
-- You SHOULD NOT make assumptions based on information not presented in the screenshot when comparing it to the instructions.
-- Your primary responsibility is to conduct a thorough assessment of the web task instruction against the outcome depicted in the screenshot and in the response, evaluating whether the actions taken align with the given instructions.
-- NOTE that the instruction may involve more than one task, for example, locating the garage and summarizing the review. Failing to complete either task, such as not providing a summary, should be considered unsuccessful.
-- NOTE that the screenshot is authentic, but the response provided by LLM is generated at the end of web browsing, and there may be discrepancies between the text and the screenshots.
-- Note the difference: 1) Result response may contradict the screenshot, then the content of the screenshot prevails, 2) The content in the Result response is not mentioned on the screenshot, choose to believe the content.

You should elaborate on how you arrived at your final evaluation and then provide a definitive verdict on whether the task has been successfully accomplished, either as 'SUCCESS' or 'FAILURE'."""

USER_PROMPT = """TASK: {task}

Result Response: {response}

{num} screenshots at the end: """

_NO_ANSWER = "(The agent did not provide an explicit final answer; evaluate based on the screenshots.)"


# ---- trajectory.pkl extraction (mirrors score_agenttrek_om2w.py scaffolding) ----
def _msg_content(io, key):
    ei = io[key]
    return ei["messages"] if isinstance(ei, dict) and "messages" in ei else ei


def _last_k_image_uris(traj, k):
    """The agent's per-turn current screenshot (last image in each engine_input),
    in trajectory order; return the last k (k=0 -> all)."""
    frames = []
    for io in traj.io_pairs:
        last_img = None
        for m in _msg_content(io, "engine_input"):
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        last_img = part["image_url"]["url"]
        if last_img:
            frames.append(last_img)
    return frames[-k:] if (k and k > 0) else frames


def _final_answer(traj):
    """Text of the agent's terminal `answer` action, scanning from the end."""
    for io in reversed(traj.io_pairs):
        msg = io["engine_output"].choices[0].message
        content = msg.content or ""
        text_out = io.get("text_output", "") or ""
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", content, re.S) \
            or re.findall(r"<tool_call>(.*?)</tool_call>", text_out, re.S)
        for c in reversed(calls):
            try:
                o = json.loads(c.strip())
                args = o.get("arguments", o.get("args", {})) or {}
                if isinstance(args, dict) and args.get("action") == "answer":
                    return str(args.get("text", "")).strip()
            except Exception:
                continue
    return ""


def _turn_has_valid_tool_call(io):
    """Lightweight check: does this turn emit a parseable computer_use tool call?"""
    m = io["engine_output"].choices[0].message
    txt = (m.content or "") + " " + (io.get("text_output", "") or "")
    for c in re.findall(r"<tool_call>(.*?)</tool_call>", txt, re.S):
        try:
            o = json.loads(c.strip())
            args = o.get("arguments", o.get("args", {})) or {}
            if o.get("name") == "computer_use" and isinstance(args, dict) and args.get("action"):
                return True
        except Exception:
            continue
    return False


def _traj_diag(traj):
    """(has_final_answer, n_turns, n_missing_tool_call) for run-summary metrics."""
    n = len(traj.io_pairs)
    miss = sum(0 if _turn_has_valid_tool_call(io) else 1 for io in traj.io_pairs)
    return bool(_final_answer(traj)), n, miss


def _build_messages(intent, traj, k):
    uris = _last_k_image_uris(traj, k)
    if not uris:
        return None
    answer = _final_answer(traj) or _NO_ANSWER
    text = USER_PROMPT.format(task=intent, response=answer, num=len(uris))
    content = [{"type": "text", "text": text}]
    for u in uris:
        content.append({"type": "image_url", "image_url": {"url": u, "detail": "high"}})
    content.append({"type": "text", "text": "Your verdict:\n"})
    return [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": content},
    ]


@backoff.on_exception(backoff.expo, (APIError, RateLimitError, APIConnectionError),
                      max_tries=8, max_time=180)
def _judge(client, model, messages):
    resp = client.chat.completions.create(
        model=model, messages=messages, max_completion_tokens=2048,
    )
    return (resp.choices[0].message.content or "") if resp.choices else ""


def _parse_verdict(text: str) -> int:
    up = (text or "").upper()
    i_s, i_f = up.rfind("SUCCESS"), up.rfind("FAILURE")
    return 1 if i_s > i_f else 0   # later verdict wins; neither -> 0


def _score_task(task_dir, client, model, k):
    rj = json.load(open(os.path.join(task_dir, "result.json")))
    mc = rj.get("make_config", {})
    intent = mc.get("task_description", "")
    tid = mc.get("task_id") or os.path.basename(task_dir)
    base = {"task_id": tid, "has_answer": False, "n_turns": 0, "n_missing": 0}
    try:
        traj = pickle.load(open(os.path.join(task_dir, "trajectory.pkl"), "rb"))
        has_ans, n_turns, n_miss = _traj_diag(traj)
        base.update({"has_answer": has_ans, "n_turns": n_turns, "n_missing": n_miss})
        messages = _build_messages(intent, traj, k)
        if messages is None:
            return {**base, "label": 0, "judge": "no screenshots in trajectory"}
        text = _judge(client, model, messages) or ""
        return {**base, "label": _parse_verdict(text), "judge": text}
    except Exception as e:
        return {**base, "label": 0, "judge": f"ERROR: {e!r}"}


def _total_tasks(task_file: str) -> int:
    if not task_file or not os.path.exists(task_file):
        return 0
    return sum(1 for line in open(task_file, encoding="utf-8") if line.strip())


def score_dir(run_dir, client, model, concurrency, k, total_tasks):
    task_dirs = [os.path.dirname(p) for p in glob.glob(os.path.join(run_dir, "repeat_*", "*", "result.json"))]
    task_dirs = sorted(d for d in task_dirs if os.path.exists(os.path.join(d, "trajectory.pkl")))
    n = len(task_dirs)
    denom = total_tasks or n
    print(f"\n### {os.path.basename(run_dir.rstrip('/'))}  (judged {n} dirs; official denom {denom})")
    results = []
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_score_task, d, client, model, k): d for d in task_dirs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == n:
                print(f"  {i}/{n}  succ={sum(x['label'] for x in results)}")
    with open(os.path.join(run_dir, "webvoyager_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    succ = sum(r["label"] for r in results)
    ans_n = sum(1 for r in results if r.get("has_answer"))
    tot_turns = sum(r.get("n_turns", 0) for r in results)
    tot_miss = sum(r.get("n_missing", 0) for r in results)
    summary = {
        "run_dir": run_dir,
        "judge_model": model,
        "judged_trajectories": n,
        "total_tasks": denom,
        "successes": succ,
        "success_rate_official_pct": round(succ / denom * 100, 2) if denom else 0.0,
        "success_rate_wo_aborted_pct": round(succ / n * 100, 2) if n else 0.0,
        # behavior diagnostics:
        "answer_rate_pct": round(ans_n / n * 100, 2) if n else 0.0,
        "missing_tool_call_rate_pct": round(tot_miss / tot_turns * 100, 2) if tot_turns else 0.0,
    }
    json.dump(summary, open(os.path.join(run_dir, "webvoyager_summary.json"), "w"), indent=2)
    print(f"  -> WebVoyager official SR {summary['success_rate_official_pct']}% "
          f"(succ {succ}/{denom}); w/o-aborted {summary['success_rate_wo_aborted_pct']}% (/{n}); "
          f"answer_rate={summary['answer_rate_pct']}% missing_tool_call={summary['missing_tool_call_rate_pct']}%"
          f"  [{os.path.join(run_dir, 'webvoyager_results.jsonl')}]")
    return summary


def main():
    ap = argparse.ArgumentParser(description="WebVoyager official (GPT-4o auto_eval) scorer for onlinem2w-molmo runs")
    ap.add_argument("run_dirs", nargs="+", help="rollout dir(s) with repeat_*/<gid>/{result.json,trajectory.pkl}")
    ap.add_argument("--eval-model", default=os.getenv("ONLINEM2W_EVAL_MODEL", "gpt-4o"))
    ap.add_argument("--eval-base-url", default=os.getenv("ONLINEM2W_EVAL_BASE_URL", ""))
    ap.add_argument("--eval-api-key", default=os.getenv("ONLINEM2W_EVAL_API_KEY", os.getenv("OPENAI_API_KEY", "")))
    ap.add_argument("--judge-max-images", type=int, default=3, help="attach last-k screenshots (0=all)")
    ap.add_argument("--task-file", default="local_infer/OpenWebRL/openwebrl/data/webvoyager_fara595.jsonl",
                    help="canonical task file; its line count is the OFFICIAL SR denominator (595).")
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    kw = {"api_key": a.eval_api_key}
    if a.eval_base_url:
        kw["base_url"] = a.eval_base_url
    client = OpenAI(**kw)
    total_tasks = _total_tasks(a.task_file)

    summaries = [score_dir(d, client, a.eval_model, a.concurrency, a.judge_max_images, total_tasks)
                 for d in a.run_dirs]
    print("\n======== WebVoyager official summary ========")
    for s in summaries:
        print(f"  official {s['success_rate_official_pct']:5.1f}%  (w/o-aborted {s['success_rate_wo_aborted_pct']:5.1f}%)  "
              f"succ={s['successes']}/{s['total_tasks']}  {os.path.basename(s['run_dir'].rstrip('/'))}")


if __name__ == "__main__":
    main()
