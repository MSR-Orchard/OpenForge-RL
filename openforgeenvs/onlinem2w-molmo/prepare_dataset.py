"""Convert raw Online-Mind2Web parquet into rollout parquet for the molmo env.

Drops legacy fields (task_dir / backend / headless / extra_text_only_tags) and
sets defaults aligned with env.OnlineMind2WebMolmoEnvConfig (1280x720 viewport,
max_steps=30). Reuses the deny_access filtering logic 1:1 from the old env.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def build_env_instance_config(
    row: dict,
    *,
    orchestrator_url: str,
    orchestrator_api_key: str,
    env_image: str,
    sandbox_timeout: int,
    sandbox_cpu: str,
    sandbox_memory: str,
    trajectory_root: str,
    eval_model: str,
    eval_base_url: str | None,
    eval_api_key: str | None,
    score_threshold: int,
    max_steps: int,
    viewport_width: int,
    viewport_height: int,
    proxy_server: str | None = None,
    proxy_username: str | None = None,
    proxy_password: str | None = None,
    browser_backend: str = "local",
    browserbase_api_key: str | None = None,
    browserbase_project_id: str | None = None,
    browserbase_proxies: bool = False,
    browseruse_api_key: str | None = None,
    browseruse_proxies: bool = False,
    browseruse_proxy_country: str | None = None,
    browseruse_cdp_url: str | None = None,
    prompt_variant: str = "qwen",
    reward_mode: str = "webjudge",
    max_consecutive_format_errors: int = 3,
    format_error_penalty: float = -1.0,
    format_gating: str = "consecutive",
    judge_requires_done: bool = False,
    judge_requires_final_answer: bool = False,
    judge_max_attached_imgs: int = 3,
    judge_timeout_secs: float = 120.0,
    drop_on_judge_failure: bool = False,
) -> dict:
    task_id = str(row["task_id"])
    website = str(row["website"])
    task_description = str(row["confirmed_task"])
    reference_length = int(row["reference_length"])

    env_make_config = {
        "task_id": task_id,
        "website": website,
        "task_description": task_description,
        "reference_length": reference_length,
        "trajectory_root": trajectory_root,
        "max_steps": max_steps,
        "viewport_width": viewport_width,
        "viewport_height": viewport_height,
        "eval_model": eval_model,
        "score_threshold": score_threshold,
        "orchestrator_url": orchestrator_url,
        "orchestrator_api_key": orchestrator_api_key,
    }
    if eval_api_key:
        env_make_config["eval_api_key"] = eval_api_key
    if eval_base_url:
        env_make_config["eval_base_url"] = eval_base_url
    if proxy_server:
        env_make_config["proxy_server"] = proxy_server
    if proxy_username:
        env_make_config["proxy_username"] = proxy_username
    if proxy_password:
        env_make_config["proxy_password"] = proxy_password
    # Non-nullable backend fields: ALWAYS emit with concrete, correctly-typed
    # values. With a MIXED-backend parquet (per-task local/browseruse), rows
    # carry different optional keys; pyarrow unifies the struct schema and
    # back-fills any missing key as None on round-trip. None then fails
    # OnlineMind2WebMolmoEnvConfig validation for the non-nullable fields
    # (browser_backend: str, *_proxies: bool). Emitting them on every row keeps
    # the struct uniform and the values valid.
    env_make_config["browser_backend"] = browser_backend
    env_make_config["browseruse_proxies"] = bool(browseruse_proxies)
    env_make_config["browserbase_proxies"] = bool(browserbase_proxies)
    # Optional[str] fields may stay conditional — None is valid for them after
    # struct unification.
    if browserbase_api_key:
        env_make_config["browserbase_api_key"] = browserbase_api_key
    if browserbase_project_id:
        env_make_config["browserbase_project_id"] = browserbase_project_id
    if browser_backend == "browseruse":
        if browseruse_api_key:
            env_make_config["browseruse_api_key"] = browseruse_api_key
        if browseruse_cdp_url:
            env_make_config["browseruse_cdp_url"] = browseruse_cdp_url
        if browseruse_proxy_country:
            env_make_config["browseruse_proxy_country"] = browseruse_proxy_country
    # Coordinate-space / prompt variant — always emit (non-nullable str).
    env_make_config["prompt_variant"] = prompt_variant

    # OpenWebRL-style gated reward config. Always emitted so RL runs are explicit
    # and the env's default can never silently change the reward behavior.
    env_make_config["reward_mode"] = reward_mode
    env_make_config["max_consecutive_format_errors"] = int(max_consecutive_format_errors)
    env_make_config["format_error_penalty"] = float(format_error_penalty)
    env_make_config["format_gating"] = format_gating
    env_make_config["judge_requires_done"] = bool(judge_requires_done)
    env_make_config["judge_requires_final_answer"] = bool(judge_requires_final_answer)
    env_make_config["judge_max_attached_imgs"] = int(judge_max_attached_imgs)
    env_make_config["judge_timeout_secs"] = float(judge_timeout_secs)
    env_make_config["drop_on_judge_failure"] = bool(drop_on_judge_failure)

    return {
        "create_client_args": {
            "base_url": orchestrator_url,
            "api_key": orchestrator_api_key,
        },
        "create_sandbox_args": {
            "image": env_image,
            "cpu": sandbox_cpu,
            "memory": sandbox_memory,
            "timeout": sandbox_timeout,
            "block_network": False,
            "use_entrypoint": True,
            "agent_port": 9999,
        },
        "env_server_port": 9999,
        "env_make_config": env_make_config,
        "env_reset_config": {
            "start_url": None,
        },
    }


def convert_dataframe(
    df: pd.DataFrame,
    *,
    orchestrator_url: str,
    orchestrator_api_key: str,
    env_image: str,
    sandbox_timeout: int,
    sandbox_cpu: str,
    sandbox_memory: str,
    trajectory_root: str,
    eval_model: str,
    eval_base_url: str | None,
    eval_api_key: str | None,
    score_threshold: int,
    max_steps: int,
    viewport_width: int,
    viewport_height: int,
    proxy_server: str | None = None,
    proxy_username: str | None = None,
    proxy_password: str | None = None,
    browser_backend: str = "local",
    browserbase_api_key: str | None = None,
    browserbase_project_id: str | None = None,
    browserbase_proxies: bool = False,
    browseruse_api_key: str | None = None,
    browseruse_proxies: bool = False,
    browseruse_proxy_country: str | None = None,
    browseruse_cdp_url: str | None = None,
    prompt_variant: str = "qwen",
    reward_mode: str = "webjudge",
    max_consecutive_format_errors: int = 3,
    format_error_penalty: float = -1.0,
    format_gating: str = "consecutive",
    judge_requires_done: bool = False,
    judge_requires_final_answer: bool = False,
    judge_max_attached_imgs: int = 3,
    judge_timeout_secs: float = 120.0,
    drop_on_judge_failure: bool = False,
    task_backend: dict | None = None,
) -> pd.DataFrame:
    rows = []
    for row in df.to_dict(orient="records"):
        # Per-task browser backend (from the access-report screen): ok->local,
        # soft_block/etc->browseruse. Falls back to the global browser_backend
        # when no per-task mapping is supplied.
        row_backend = (
            task_backend.get(str(row["task_id"]), browser_backend)
            if task_backend else browser_backend
        )
        env_instance_config = build_env_instance_config(
            row,
            orchestrator_url=orchestrator_url,
            orchestrator_api_key=orchestrator_api_key,
            env_image=env_image,
            sandbox_timeout=sandbox_timeout,
            sandbox_cpu=sandbox_cpu,
            sandbox_memory=sandbox_memory,
            trajectory_root=trajectory_root,
            eval_model=eval_model,
            eval_base_url=eval_base_url,
            eval_api_key=eval_api_key,
            score_threshold=score_threshold,
            max_steps=max_steps,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            proxy_server=proxy_server,
            proxy_username=proxy_username,
            proxy_password=proxy_password,
            browser_backend=row_backend,
            browserbase_api_key=browserbase_api_key,
            browserbase_project_id=browserbase_project_id,
            browserbase_proxies=browserbase_proxies,
            browseruse_api_key=browseruse_api_key,
            browseruse_proxies=browseruse_proxies,
            browseruse_proxy_country=browseruse_proxy_country,
            browseruse_cdp_url=browseruse_cdp_url,
            prompt_variant=prompt_variant,
            reward_mode=reward_mode,
            max_consecutive_format_errors=max_consecutive_format_errors,
            format_error_penalty=format_error_penalty,
            format_gating=format_gating,
            judge_requires_done=judge_requires_done,
            judge_requires_final_answer=judge_requires_final_answer,
            judge_max_attached_imgs=judge_max_attached_imgs,
            judge_timeout_secs=judge_timeout_secs,
            drop_on_judge_failure=drop_on_judge_failure,
        )
        rows.append(
            {
                "data_source": "onlinem2w",
                "prompt": row["confirmed_task"],
                "ability": "web_navigation",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": "",
                },
                "extra_info": {
                    "task_id": row["task_id"],
                    "website": row["website"],
                    "reference_length": int(row["reference_length"]),
                    # min_steps drives StepCurriculumSampler bucketing. Our RL pool has
                    # no real step count; reference_length is the WebGym `difficulty`
                    # (1..9, set by convert_sft_jsonl_to_parquet), used as the proxy.
                    "min_steps": int(row["reference_length"]),
                    "level": row.get("level"),
                    "env_instance_config": env_instance_config,
                },
            }
        )
    return pd.DataFrame(rows)


_SOFT_BLOCK_TITLE_PATTERNS: tuple[str, ...] = (
    "just a moment",
    "access denied",
    "attention required",
    "please verify",
    "cloudflare",
    "are you human",
    "security check",
    "checking your browser",
)


def _is_soft_blocked_title(title: str) -> bool:
    if not title:
        return False
    lowered = title.lower()
    return any(pat in lowered for pat in _SOFT_BLOCK_TITLE_PATTERNS)


def load_blocked_task_ids(report_path: Path | None) -> set[str]:
    if report_path is None or not report_path.exists():
        return set()

    blocked_task_ids: set[str] = set()
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "ok":
            blocked_task_ids.add(str(record["task_id"]))
            continue
        if _is_soft_blocked_title(record.get("title") or ""):
            blocked_task_ids.add(str(record["task_id"]))
    return blocked_task_ids


def load_access_status(report_path: Path | None) -> dict[str, str]:
    """Load {task_id -> status} from a screen_rl_pool_local.py access report."""
    status: dict[str, str] = {}
    if report_path is None or not report_path.exists():
        return status
    for line in report_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        status[str(rec["task_id"])] = rec.get("status", "")
    return status


def assign_backends_and_filter(
    df: pd.DataFrame,
    *,
    status_map: dict[str, str],
    local_statuses: set[str],
    browseruse_statuses: set[str],
    default_backend: str,
) -> tuple[pd.DataFrame, dict[str, str], Counter]:
    """Route each task to a browser backend by its screened status and drop the rest.

    local_statuses  -> browser_backend="local"   (e.g. {"ok"})
    browseruse_statuses -> "browseruse"           (e.g. {"soft_block","timeout","reset_error"})
    status missing from the report -> default_backend (task wasn't screened)
    any other status (dns_fail/cert_fail/...) -> DROPPED.
    Returns (kept_df, {task_id->backend}, dropped_status_counts).
    """
    backends: dict[str, str] = {}
    keep_mask: list[bool] = []
    dropped: Counter = Counter()
    for tid in df["task_id"].astype(str):
        st = status_map.get(tid)
        if st is None:
            backends[tid] = default_backend
            keep_mask.append(True)
        elif st in local_statuses:
            backends[tid] = "local"
            keep_mask.append(True)
        elif st in browseruse_statuses:
            backends[tid] = "browseruse"
            keep_mask.append(True)
        else:
            keep_mask.append(False)
            dropped[st] += 1
    kept = df.loc[keep_mask].reset_index(drop=True)
    return kept, backends, dropped


def filter_accessible_tasks(
    df: pd.DataFrame,
    *,
    blocked_task_ids: set[str],
) -> pd.DataFrame:
    out = df
    if blocked_task_ids:
        task_ids = out["task_id"].astype(str)
        out = out.loc[~task_ids.isin(blocked_task_ids)]
    return out.reset_index(drop=True)


def split_train_val(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df.copy(), df.copy()

    shuffled = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    train_size = int(len(shuffled) * train_ratio)
    train_size = max(1, min(train_size, len(shuffled) - 1)) if len(shuffled) > 1 else len(shuffled)
    train_df = shuffled.iloc[:train_size].reset_index(drop=True)
    val_df = shuffled.iloc[train_size:].reset_index(drop=True)
    return train_df, val_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Online-Mind2Web parquet into rollout parquet (molmo env).")
    parser.add_argument("--input", required=True, help="Path to raw Online-Mind2Web parquet.")
    parser.add_argument("--output", default="", help="Path to single output rollout parquet.")
    parser.add_argument("--train-output", default="", help="Path to train rollout parquet.")
    parser.add_argument("--val-output", default="", help="Path to val rollout parquet.")
    parser.add_argument(
        "--deny-report",
        default="openforgeenvs/onlinem2w-molmo/om2w_data/deny_access_report.jsonl",
        help="Path to deny/error access report used to filter inaccessible tasks.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--orchestrator-url", required=True)
    parser.add_argument("--orchestrator-api-key", default="dummy")
    parser.add_argument("--env-image", required=True, help="Container image for the molmo env server.")
    parser.add_argument("--sandbox-timeout", type=int, default=1800)
    parser.add_argument("--sandbox-cpu", default="2")
    parser.add_argument("--sandbox-memory", default="4Gi")
    parser.add_argument("--trajectory-root", default="/tmp/onlinem2w_molmo_runs")
    parser.add_argument("--eval-model", default="o4-mini")
    parser.add_argument("--eval-base-url", default="")
    parser.add_argument("--eval-api-key", default="")
    parser.add_argument("--score-threshold", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--viewport-width", type=int, default=1280)
    parser.add_argument("--viewport-height", type=int, default=720)
    parser.add_argument(
        "--proxy-server",
        default="",
        help="Optional Playwright proxy URL (e.g. http://gw.dataimpulse.com:823). Empty disables proxy.",
    )
    parser.add_argument("--proxy-username", default="", help="Proxy username if required.")
    parser.add_argument("--proxy-password", default="", help="Proxy password if required.")
    parser.add_argument(
        "--browser-backend",
        default="local",
        choices=["local", "browserbase", "browseruse"],
        help="Browser backend: 'local' = in-sandbox Playwright Chromium (optionally via "
             "--proxy-*); 'browserbase' = Browserbase cloud browser; 'browseruse' = "
             "browser-use Cloud hosted Chromium over CDP. Cloud backends are mutually "
             "exclusive with --proxy-server.",
    )
    parser.add_argument(
        "--browserbase-api-key",
        default="",
        help="Browserbase API key (used when --browser-backend browserbase).",
    )
    parser.add_argument(
        "--browserbase-project-id",
        default="",
        help="Browserbase project ID (used when --browser-backend browserbase).",
    )
    parser.add_argument(
        "--browserbase-proxies",
        action="store_true",
        help="Enable Browserbase built-in residential proxies (billed per-GB, "
             "VERY expensive). OFF by default; only used when --browser-backend "
             "browserbase.",
    )
    parser.add_argument(
        "--browseruse-api-key",
        default="",
        help="browser-use Cloud API key (used when --browser-backend browseruse).",
    )
    parser.add_argument(
        "--browseruse-proxies",
        action="store_true",
        help="Enable browser-use Cloud residential proxy (paid add-on). OFF by "
             "default; only used when --browser-backend browseruse.",
    )
    parser.add_argument(
        "--browseruse-proxy-country",
        default="",
        help="browser-use proxy country code (e.g. us). Only used with "
             "--browseruse-proxies.",
    )
    parser.add_argument(
        "--browseruse-cdp-url",
        default="",
        help="Optional: connect Playwright directly to this browser-use CDP URL "
             "instead of creating a session via the SDK (API seam / escape hatch).",
    )
    parser.add_argument(
        "--prompt-variant",
        default="qwen",
        choices=["qwen", "kimi"],
        help="Agent prompt + coordinate space: 'qwen' = 1000-grid integer coords "
             "(default); 'kimi' = normalized [0,1] float coords for Kimi-2.5.",
    )
    # --- OpenWebRL-style gated reward (for RL training) ---
    parser.add_argument(
        "--reward-mode",
        default="webjudge",
        choices=["webjudge", "agenttrek", "openwebrl_actionhistory"],
        help="Judge that produces J: 'webjudge' (strict per-image, default) / "
             "'agenttrek' (lenient single-call, matches the offline scorer) / "
             "'openwebrl_actionhistory' (recent screenshots + action history, "
             "SUCCESS/NOT SUCCESS).",
    )
    parser.add_argument(
        "--max-consecutive-format-errors",
        type=int,
        default=3,
        help="Consecutive unparseable model outputs that terminate the episode "
             "with format_error_penalty (0 disables).",
    )
    parser.add_argument("--format-error-penalty", type=float, default=-1.0)
    parser.add_argument(
        "--format-gating",
        default="consecutive",
        choices=["consecutive", "terminal", "strict"],
        help="Trajectory format gate: 'consecutive' (default) / 'terminal' "
             "(terminal step must parse) / 'strict' (any parse error zeroes R).",
    )
    parser.add_argument(
        "--judge-requires-done",
        action="store_true",
        help="Skip the judge (R=0) when the episode ends via max_steps rather "
             "than a terminate/answer action.",
    )
    parser.add_argument(
        "--judge-requires-final-answer",
        action="store_true",
        help="Skip the judge (R=0) when there is no final answer.",
    )
    parser.add_argument("--judge-max-attached-imgs", type=int, default=3)
    parser.add_argument("--judge-timeout-secs", type=float, default=120.0)
    parser.add_argument(
        "--drop-on-judge-failure",
        action="store_true",
        help="On judge failure, flag the trajectory for trainer-side drop "
             "instead of scoring it 0.0.",
    )
    # --- Per-task backend routing from a local-accessibility screen report ---
    parser.add_argument(
        "--access-report",
        default="",
        help="Path to screen_rl_pool_local.py JSONL. When set, each task's "
             "browser_backend is chosen by its screened status (see "
             "--status-local/--status-browseruse); other statuses are DROPPED. "
             "Overrides the single --browser-backend per row.",
    )
    parser.add_argument(
        "--status-local",
        default="ok",
        help="Comma-separated statuses routed to browser_backend=local (default: ok).",
    )
    parser.add_argument(
        "--status-browseruse",
        default="soft_block,timeout,reset_error",
        help="Comma-separated statuses routed to browser_backend=browseruse "
             "(default: soft_block,timeout,reset_error). Statuses in neither set "
             "(e.g. dns_fail,cert_fail) are dropped.",
    )
    parser.add_argument(
        "--status-default-backend",
        default="browseruse",
        choices=["local", "browseruse"],
        help="Backend for tasks absent from the access report (not screened).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None
    train_output_path = Path(args.train_output) if args.train_output else None
    val_output_path = Path(args.val_output) if args.val_output else None

    has_single_output = output_path is not None
    has_split_output = train_output_path is not None and val_output_path is not None
    if not has_single_output and not has_split_output:
        raise ValueError("Must provide either --output or both --train-output and --val-output")
    if has_single_output and (train_output_path is not None or val_output_path is not None):
        raise ValueError("Use either --output or --train-output/--val-output, not both")
    if (train_output_path is None) != (val_output_path is None):
        raise ValueError("--train-output and --val-output must be provided together")
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")
    if args.browser_backend in ("browserbase", "browseruse") and args.proxy_server:
        raise ValueError(
            f"--browser-backend {args.browser_backend} and --proxy-server are mutually "
            "exclusive; set only one egress path"
        )

    df = pd.read_parquet(input_path)
    expected_columns = {"task_id", "confirmed_task", "website", "reference_length"}
    missing = expected_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {sorted(missing)}")

    blocked_task_ids = load_blocked_task_ids(Path(args.deny_report) if args.deny_report else None)
    filtered_df = filter_accessible_tasks(df, blocked_task_ids=blocked_task_ids)

    # Per-task browser backend from the local-accessibility screen (optional).
    task_backend: dict | None = None
    backend_dist: dict = {}
    if args.access_report:
        status_map = load_access_status(Path(args.access_report))
        local_set = {s.strip() for s in args.status_local.split(",") if s.strip()}
        bu_set = {s.strip() for s in args.status_browseruse.split(",") if s.strip()}
        filtered_df, task_backend, dropped = assign_backends_and_filter(
            filtered_df,
            status_map=status_map,
            local_statuses=local_set,
            browseruse_statuses=bu_set,
            default_backend=args.status_default_backend,
        )
        backend_dist = dict(Counter(
            task_backend[t] for t in filtered_df["task_id"].astype(str)
        ))
        print(json.dumps({"access_report_routing": {
            "report": args.access_report,
            "kept": int(len(filtered_df)),
            "backend_dist": backend_dist,
            "dropped_by_status": dict(dropped),
        }}, indent=2))

    common_kwargs = dict(
        orchestrator_url=args.orchestrator_url,
        orchestrator_api_key=args.orchestrator_api_key,
        env_image=args.env_image,
        sandbox_timeout=args.sandbox_timeout,
        sandbox_cpu=args.sandbox_cpu,
        sandbox_memory=args.sandbox_memory,
        trajectory_root=args.trajectory_root,
        eval_model=args.eval_model,
        eval_base_url=args.eval_base_url or None,
        eval_api_key=args.eval_api_key or None,
        score_threshold=args.score_threshold,
        max_steps=args.max_steps,
        viewport_width=args.viewport_width,
        viewport_height=args.viewport_height,
        proxy_server=args.proxy_server or None,
        proxy_username=args.proxy_username or None,
        proxy_password=args.proxy_password or None,
        browser_backend=args.browser_backend,
        browserbase_api_key=args.browserbase_api_key or None,
        browserbase_project_id=args.browserbase_project_id or None,
        browserbase_proxies=args.browserbase_proxies,
        browseruse_api_key=args.browseruse_api_key or None,
        browseruse_proxies=args.browseruse_proxies,
        browseruse_proxy_country=args.browseruse_proxy_country or None,
        browseruse_cdp_url=args.browseruse_cdp_url or None,
        prompt_variant=args.prompt_variant,
        reward_mode=args.reward_mode,
        max_consecutive_format_errors=args.max_consecutive_format_errors,
        format_error_penalty=args.format_error_penalty,
        format_gating=args.format_gating,
        judge_requires_done=args.judge_requires_done,
        judge_requires_final_answer=args.judge_requires_final_answer,
        judge_max_attached_imgs=args.judge_max_attached_imgs,
        judge_timeout_secs=args.judge_timeout_secs,
        drop_on_judge_failure=args.drop_on_judge_failure,
        task_backend=task_backend,
    )

    if has_single_output:
        converted = convert_dataframe(filtered_df, **common_kwargs)
        assert output_path is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        converted.to_parquet(output_path, index=False)
        preview = converted.iloc[0].to_dict() if len(converted) else {}
        print(json.dumps({
            "rows_raw": len(df),
            "rows_filtered": len(filtered_df),
            "blocked_tasks": len(blocked_task_ids),
            "backend_dist": backend_dist,
            "output": str(output_path),
            "preview": preview,
        }, indent=2))
        return

    train_df, val_df = split_train_val(filtered_df, train_ratio=args.train_ratio, random_seed=args.random_seed)
    converted_train = convert_dataframe(train_df, **common_kwargs)
    converted_val = convert_dataframe(val_df, **common_kwargs)

    assert train_output_path is not None and val_output_path is not None
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    val_output_path.parent.mkdir(parents=True, exist_ok=True)
    converted_train.to_parquet(train_output_path, index=False)
    converted_val.to_parquet(val_output_path, index=False)

    print(json.dumps({
        "rows_raw": len(df),
        "rows_filtered": len(filtered_df),
        "blocked_tasks": len(blocked_task_ids),
        "train_rows": len(converted_train),
        "val_rows": len(converted_val),
        "train_output": str(train_output_path),
        "val_output": str(val_output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
