"""Screen the RL task pool for site accessibility using the IN-POD LOCAL browser.

Goal: browser-use Cloud is expensive. Before committing an RL run to it, find
out how many of the pool's start URLs are actually reachable using only the
sandbox pod's local Chromium (browser_backend="local", no browseruse, no
residential proxy). This drives the SAME orchestrator -> pod -> env_server
/make + /reset path a real rollout uses, so "reset succeeds" == "a rollout
could actually start on this task".

For each task we spin a sandbox, POST /make, POST /reset to the start URL, and
classify the outcome:
  * ok          -> reset returned an observation, page title not a soft-block
  * soft_block  -> loaded but title looks like cloudflare/captcha/"just a moment"
  * dns_fail / conn_fail / tunnel_fail / timeout / cert_fail / http_block /
    reset_error / screen_timeout -> reset failed (site unreachable from the pod)

Output is a deny-report JSONL compatible with prepare_dataset.load_blocked_task_ids
(any status != "ok" is treated as blocked), plus a summary. Pass the report to
prepare_dataset.py via --deny-report to drop inaccessible tasks, and/or switch
the RL run to --browser-backend local for the accessible subset.

  python openforgeenvs/onlinem2w-molmo/screen_rl_pool_local.py \
      --pool data/onlinem2w_train/rl_pool_combined.jsonl \
      --orchestrator-url http://127.0.0.1:8080 --orchestrator-api-key <your-api-key> \
      --env-image mysandboxacr1769588433.azurecr.io/onlinem2w-molmo-env:latest \
      --output data/onlinem2w_train/rl_pool_local_access_report.jsonl \
      --concurrency 16 [--limit 50]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.parse
from collections import Counter

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_ENV_DIR = os.path.join(_REPO_ROOT, "openforgeenvs", "onlinem2w-molmo")
for p in (_REPO_ROOT, _ENV_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from openforgerl.errors import EnvError  # noqa: E402
from openforgerl.rollout_core import (  # noqa: E402
    _call_with_retry_on_connect,
    _unwrap_env_call_result,
    parse_env_config,
)
from openforgerl.orchard_compat import AsyncSandboxClient  # noqa: E402

from prepare_dataset import build_env_instance_config, _is_soft_blocked_title  # noqa: E402


def _classify_error(msg: str) -> str:
    m = msg or ""
    table = [
        ("ERR_NAME_NOT_RESOLVED", "dns_fail"),
        ("ERR_TUNNEL_CONNECTION_FAILED", "tunnel_fail"),
        ("ERR_PROXY", "tunnel_fail"),
        ("ERR_CONNECTION_REFUSED", "conn_fail"),
        ("ERR_CONNECTION_RESET", "conn_fail"),
        ("ERR_CONNECTION_CLOSED", "conn_fail"),
        ("ERR_CONNECTION_TIMED_OUT", "timeout"),
        ("ERR_TIMED_OUT", "timeout"),
        ("Timeout", "timeout"),
        ("ERR_CERT", "cert_fail"),
        ("ERR_SSL", "cert_fail"),
        ("ERR_HTTP_RESPONSE_CODE_FAILURE", "http_block"),
        ("ERR_ABORTED", "aborted"),
        ("ERR_ADDRESS_UNREACHABLE", "conn_fail"),
        ("ERR_EMPTY_RESPONSE", "conn_fail"),
    ]
    for needle, label in table:
        if needle in m:
            return label
    return "reset_error"


def _rows_from_jsonl(path: str) -> list[dict]:
    """Map pool jsonl rows to the schema build_env_instance_config expects."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            task_id = rec.get("task_id")
            website = (rec.get("website") or "").strip()
            task_name = (rec.get("task_name") or rec.get("confirmed_task") or "").strip()
            if task_id is None or not website or not task_name:
                continue
            try:
                ref_len = int(rec.get("difficulty", 0) or 0) or 1
            except (TypeError, ValueError):
                ref_len = 1
            rows.append({
                "task_id": str(task_id),
                "website": website,
                "confirmed_task": task_name,
                "reference_length": ref_len,
            })
    return rows


async def _screen_one(row: dict, args, sem: asyncio.Semaphore) -> dict:
    base = {"task_id": row["task_id"], "website": row["website"]}
    cfg_dict = build_env_instance_config(
        row,
        orchestrator_url=args.orchestrator_url,
        orchestrator_api_key=args.orchestrator_api_key,
        env_image=args.env_image,
        sandbox_timeout=args.sandbox_timeout,
        sandbox_cpu=args.sandbox_cpu,
        sandbox_memory=args.sandbox_memory,
        trajectory_root="/tmp/onlinem2w_molmo_screen",
        eval_model="none",            # reset-only screen: judge never runs
        eval_base_url=None,
        eval_api_key="none",
        score_threshold=3,
        max_steps=1,
        viewport_width=args.viewport_width,
        viewport_height=args.viewport_height,
        browser_backend="local",      # <-- in-pod Chromium, NO browseruse
    )
    env_config = parse_env_config(cfg_dict)

    async def _run() -> dict:
        client_args = env_config.create_client_args.model_dump()
        async with AsyncSandboxClient(**client_args) as client:
            sandbox_args = env_config.create_sandbox_args.model_dump()
            async with await client.create_sandbox(**sandbox_args) as sandbox:
                r = await _call_with_retry_on_connect(
                    sandbox, method="POST", path="/make",
                    port=env_config.env_server_port,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps(env_config.env_make_config),
                )
                session_info = _unwrap_env_call_result(r, "env/make", required_keys=["session"])
                r = await _call_with_retry_on_connect(
                    sandbox, method="POST", path="/reset",
                    port=env_config.env_server_port,
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({
                        "session_info": session_info["session"],
                        "reset_config": env_config.env_reset_config,
                    }),
                )
                payload = _unwrap_env_call_result(r, "env/reset", required_keys=["observation", "info"])
                info = payload.get("info") or {}
                title = info.get("title", "") or ""
                url = info.get("url", "") or ""
                status = "soft_block" if _is_soft_blocked_title(title) else "ok"
                return {**base, "status": status, "final_url": url, "title": title, "error": ""}

    async with sem:
        try:
            return await asyncio.wait_for(_run(), timeout=args.per_task_timeout)
        except asyncio.TimeoutError:
            return {**base, "status": "screen_timeout", "final_url": "", "title": "",
                    "error": f"screen exceeded {args.per_task_timeout}s"}
        except EnvError as e:
            msg = str(e)
            return {**base, "status": _classify_error(msg), "final_url": "", "title": "", "error": msg[:400]}
        except Exception as e:  # sandbox/orchestrator/other
            return {**base, "status": "infra_error", "final_url": "", "title": "", "error": repr(e)[:400]}


async def _main_async(args) -> None:
    rows = _rows_from_jsonl(args.pool)
    if args.limit:
        rows = rows[: args.limit]
    print(f"screening {len(rows)} tasks via in-pod LOCAL browser, concurrency={args.concurrency}")

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [asyncio.create_task(_screen_one(r, args, sem)) for r in rows]

    results: list[dict] = []
    t0 = time.time()
    out_f = open(args.output, "w", encoding="utf-8")
    done = 0
    for fut in asyncio.as_completed(tasks):
        res = await fut
        results.append(res)
        out_f.write(json.dumps(res) + "\n")
        out_f.flush()
        done += 1
        if done % 25 == 0 or done == len(rows):
            ok = sum(1 for r in results if r["status"] == "ok")
            print(f"  {done}/{len(rows)}  ok={ok} ({100*ok/max(done,1):.1f}%)  elapsed={time.time()-t0:.0f}s")
    out_f.close()

    by_status = Counter(r["status"] for r in results)
    ok = by_status.get("ok", 0)

    def _host(w: str) -> str:
        return urllib.parse.urlparse(w if "://" in w else "http://" + w).netloc.lower()

    blocked_hosts = Counter(_host(r["website"]) for r in results if r["status"] != "ok")
    summary = {
        "pool": args.pool,
        "report": args.output,
        "total": len(results),
        "accessible_ok": ok,
        "accessible_pct": round(100 * ok / max(len(results), 1), 2),
        "by_status": dict(by_status.most_common()),
        "top_blocked_domains": blocked_hosts.most_common(20),
    }
    with open(args.output.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Screen RL pool site accessibility via in-pod local browser.")
    ap.add_argument("--pool", default="data/onlinem2w_train/rl_pool_combined.jsonl")
    ap.add_argument("--output", default="data/onlinem2w_train/rl_pool_local_access_report.jsonl")
    ap.add_argument("--orchestrator-url", default=os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--orchestrator-api-key", default=os.getenv("SANDBOX_API_KEY", ""))
    ap.add_argument("--env-image", default=os.getenv("ONLINEM2W_IMAGE", "mysandboxacr1769588433.azurecr.io/onlinem2w-molmo-env:latest"))
    ap.add_argument("--sandbox-cpu", default="2")
    ap.add_argument("--sandbox-memory", default="6Gi")
    ap.add_argument("--sandbox-timeout", type=int, default=600)
    ap.add_argument("--viewport-width", type=int, default=1280)
    ap.add_argument("--viewport-height", type=int, default=720)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--per-task-timeout", type=float, default=180.0)
    ap.add_argument("--limit", type=int, default=0, help="screen only first N tasks (smoke)")
    args = ap.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
