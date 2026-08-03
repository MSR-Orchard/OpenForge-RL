"""OnlineMind2Web env adapted to molmoweb harness for Qwen3-VL.

Wraps molmoweb's LocalBrowserEnv + execute_action pipeline behind the
make/reset/step/close protocol expected by env_server.py. All Playwright
state lives in a sync BrowserEnv; we offload its calls to a thread executor
so the FastAPI loop stays responsive.

Reward semantics:
  * Non-terminal step: 0.0
  * Parse error / unsupported action: 0.0 (no penalty)
  * Terminal success (WebJudge says success): 1.0
  * Terminal failure / max_steps without success: 0.0

WebJudge is invoked exactly once per episode: on `terminate`/`answer` from the
agent, OR on max_steps reaching. result.json is written on every step (with
final-only fields filled at episode end) to make crash recovery / debugging
sane.
"""
from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from openforgerl.rollout_types import TextResponse

# molmoweb (made importable via PYTHONPATH=/app/env/molmoweb in Dockerfile)
from agent.actions import (
    ALL_ACTIONS,
    Goto,
    MouseClick,
    MouseDragAndDrop,
    MouseMove,
    ReportInfeasible,
    SendMsgToUser,
)
from utils.envs.action_executor import execute_action
from utils.envs.browser_env import BrowserEnv, BrowserbaseEnv, BrowseruseEnv, SimpleEnv

# webjudge (also via PYTHONPATH; molmoweb subpath)
from benchmarks.judges.utils import OpenaiEngine
from benchmarks.judges.webjudge_online_mind2web import WebJudge_Online_Mind2Web_eval

from projection import onlinem2w_molmo_projection
from prompts import get_prompt_set


logger = logging.getLogger(__name__)


# ----------------------------- Config models -----------------------------


class OnlineMind2WebMolmoEnvConfig(BaseModel):
    task_id: str
    website: str
    task_description: str
    reference_length: int | None = None

    max_steps: int = 30
    viewport_width: int = 1280
    viewport_height: int = 720

    trajectory_root: str = "/tmp/onlinem2w_molmo_runs"
    return_screenshot: bool = True

    # WebJudge
    score_threshold: int = 3
    eval_model: str = "o4-mini"
    eval_base_url: str | None = None
    eval_api_key: str | None = None

    # ------------------------------------------------------------------
    # OpenWebRL-style gated reward (for RL training).
    #
    # Final per-episode reward R is a gated combination of a rule-based
    # format check and an LLM-as-a-judge success score J (see step()):
    #     R = format_error_penalty   if the episode terminates due to
    #                                 repeated (consecutive) format errors
    #     R = 0.0                     if the format gate fails, or the judge
    #                                 is skipped by a gating rule below
    #     R = float(J)               otherwise (J in {0, 1})
    # All judge "constraints" are expressed via THIS env's JSON computer_use
    # parse signals (projection's `is_valid`), NOT OpenWebRL's
    # <think>/<action>/<tool_call> format. Defaults below reproduce the
    # current behavior exactly (webjudge, no -1 penalty fires in practice,
    # judge runs on max_steps too).
    # ------------------------------------------------------------------

    # Which judge produces J:
    #   "webjudge"               -> strict per-image OSU WebJudge (current default)
    #   "agenttrek"              -> lenient single-call OSU AgentTrek protocol;
    #                               matches examples/inference/score_agenttrek_om2w.py
    #   "openwebrl_actionhistory"-> action-history judge (recent screenshots +
    #                               action history + final answer; SUCCESS/NOT SUCCESS)
    reward_mode: str = "webjudge"

    # Repeated-format-error termination -> R = format_error_penalty.
    # Counts CONSECUTIVE steps whose model output failed to parse into a valid
    # computer_use action (projection is_valid == 0). 0 disables the penalty.
    max_consecutive_format_errors: int = 3
    format_error_penalty: float = -1.0

    # Trajectory-level format gating applied at termination:
    #   "consecutive" -> only the consecutive-error penalty above (recommended;
    #                    isolated parse errors do not zero a recovering episode)
    #   "terminal"    -> the terminal step must itself be format-valid, else R=0
    #   "strict"      -> ANY format-invalid turn zeroes the episode (R=0); most
    #                    faithful to OpenWebRL F-gating but high variance
    format_gating: str = "consecutive"

    # Judge gating (skip the judge -> J=0 without an API call):
    #   judge_requires_done         -> max_steps termination (no terminate/answer)
    #                                  is NOT judged (J=0)
    #   judge_requires_final_answer -> an empty final answer (no [ANSWER]/[EXIT])
    #                                  is NOT judged (J=0)
    judge_requires_done: bool = False
    judge_requires_final_answer: bool = False

    # Action-history judge: number of most-recent screenshots to attach.
    judge_max_attached_imgs: int = 3
    # Per-episode judge wall-clock cap (seconds). Kept well under the 300s
    # orchestrator HTTP cap. Judge timeout is treated as a judge failure.
    judge_timeout_secs: float = 120.0
    # On judge failure (exception or timeout): if True, flag the trajectory for
    # trainer-side drop (info["drop_trajectory"]) instead of scoring it 0.0.
    drop_on_judge_failure: bool = False

    # BrowserEnv knob. Default OFF: when True, BrowserEnv.reset chains internal
    # navigate retries on the first goto (bing-warmup fallback, proxy retry,
    # etc) which can stack to >5 min and trip the orchestrator's 300s HTTP cap
    # — all 18 observed io_pairs=0 / 300s-timeout failures in
    # react-Qwen3-VL-4B-Thinking-h3-v0.5 came from this path. With it OFF,
    # a failing goto raises within ~60s, the model sees last_action_error,
    # and the rollout can recover by changing strategy.
    robust_navigation: bool = False

    # Optional Playwright proxy (used to bypass anti-bot blocks on residential traffic).
    # Only consulted when browser_backend == "local".
    proxy_server: str | None = None
    proxy_username: str | None = None
    proxy_password: str | None = None

    # Prompt + coordinate-space variant. Drives BOTH the system prompt and the
    # coordinate->pixel scaling so they can never disagree:
    #   "qwen" (default) -> 1000x1000 integer grid (matches the SFT data / Qwen3-VL)
    #   "kimi"           -> normalized [0,1] float coords (for Kimi-2.5)
    prompt_variant: str = "qwen"

    # Browser backend selector:
    #   "local"       -> in-sandbox Playwright Chromium (SimpleEnv), optionally
    #                    routed through the proxy_* fields above (e.g. DataImpulse).
    #   "browserbase" -> Browserbase cloud browser (BrowserbaseEnv) with built-in
    #                    residential proxies + CAPTCHA solving.
    #   "browseruse"  -> browser-use Cloud hosted Chromium (BrowseruseEnv) over CDP.
    # The egress paths are mutually exclusive — exactly one per run (see the
    # validator below).
    browser_backend: str = "local"
    browserbase_api_key: str | None = None
    browserbase_project_id: str | None = None
    # Browserbase residential proxies are billed per-GB and are VERY expensive.
    # Default OFF; only flip to True for tasks that genuinely need a residential
    # exit IP. Ignored unless browser_backend == "browserbase".
    browserbase_proxies: bool = False

    # browser-use Cloud (browser_backend == "browseruse").
    browseruse_api_key: str | None = None
    # browser-use Cloud residential proxy is a paid add-on. Default OFF
    # (proxy默认关闭); flip to True (+ optional country) to opt in.
    browseruse_proxies: bool = False
    browseruse_proxy_country: str | None = None
    # Optional API seam: connect Playwright directly to this CDP endpoint instead
    # of creating a browser-use session in-code (skips the SDK call entirely).
    browseruse_cdp_url: str | None = None

    # Orchestrator metadata (carried for parity with old env, unused here)
    orchestrator_url: str | None = None
    orchestrator_api_key: str | None = None
    sandbox_id: str | None = None

    @model_validator(mode="after")
    def _check_browser_backend(self) -> "OnlineMind2WebMolmoEnvConfig":
        if self.browser_backend not in ("local", "browserbase", "browseruse"):
            raise ValueError(
                f"browser_backend must be 'local', 'browserbase' or 'browseruse', "
                f"got {self.browser_backend!r}"
            )
        if self.browser_backend in ("browserbase", "browseruse") and self.proxy_server:
            raise ValueError(
                f"browser_backend={self.browser_backend!r} and proxy_server are mutually "
                "exclusive — set only one egress path"
            )
        if self.prompt_variant not in ("qwen", "kimi"):
            raise ValueError(
                f"prompt_variant must be 'qwen' or 'kimi', got {self.prompt_variant!r}"
            )
        if self.reward_mode not in ("webjudge", "agenttrek", "openwebrl_actionhistory"):
            raise ValueError(
                "reward_mode must be 'webjudge', 'agenttrek' or "
                f"'openwebrl_actionhistory', got {self.reward_mode!r}"
            )
        if self.format_gating not in ("consecutive", "terminal", "strict"):
            raise ValueError(
                "format_gating must be 'consecutive', 'terminal' or 'strict', "
                f"got {self.format_gating!r}"
            )
        return self


class OnlineMind2WebMolmoResetConfig(BaseModel):
    start_url: str | None = None


class EnvState(str, Enum):
    INIT_FAILED = "init_failed"
    INIT_SUCCEEDED = "init_succeeded"
    RESET_SUCCEEDED = "reset_succeeded"
    STEP_SUCCEEDED = "step_succeeded"
    STEP_FAILED = "step_failed"
    CLOSE_SUCCEEDED = "close_succeeded"


class SessionInfo(BaseModel):
    session_id: str
    start_time: str | None = None
    last_updated_time: str | None = None
    pod_name: str | None = None
    pod_namespace: str | None = None
    pod_ip: str | None = None


class OnlineMind2WebMolmoSession:
    def __init__(self, env: "OnlineMind2WebMolmoEnv", session_info: SessionInfo):
        self.env = env
        self.session_info = session_info

    @classmethod
    def create(cls, env: "OnlineMind2WebMolmoEnv", session_id: str) -> "OnlineMind2WebMolmoSession":
        now = str(datetime.datetime.now(datetime.timezone.utc))
        return cls(env, SessionInfo(session_id=session_id, start_time=now, last_updated_time=now))

    def touch(self) -> None:
        self.session_info.last_updated_time = str(datetime.datetime.now(datetime.timezone.utc))


# ----------------------------- Env class -----------------------------


_TERMINATE_KEYWORDS = ("[EXIT]", "[ANSWER]")

# Hard upper bound on a single browser.step call. Playwright's own goto/click
# timeouts (60s/30s) plus internal auto-wait can stack to 200-300s on hung
# pages, which trips the orchestrator's 300s HTTP cap and kills the rollout
# before any meaningful retry. We wrap browser.step in asyncio.wait_for so
# that an episode never blocks here for more than this many seconds; on
# timeout we close + reopen the browser and surface `browser_action_timeout`
# to the model via info['error'] so it can change strategy.
_SINGLE_STEP_TIMEOUT_S: float = 90.0


class OnlineMind2WebMolmoEnv:
    def __init__(self, config: OnlineMind2WebMolmoEnvConfig):
        self.config = config
        self.state = EnvState.INIT_FAILED.value

        self._step_idx: int = 0
        self._is_done: bool = False
        self._success: bool = False
        self._last_reward: float = 0.0
        # Gated-reward bookkeeping: consecutive model-side format errors
        # (projection is_valid == 0) and whether any format error occurred.
        self._consecutive_format_errors: int = 0
        self._any_format_error: bool = False

        self._cursor_xy: tuple[float, float] = (
            config.viewport_width / 2.0,
            config.viewport_height / 2.0,
        )
        self._past_actions: list[dict[str, Any]] = []
        self._final_result_response: str = ""

        self._session_id: str = ""
        self._trajectory_dir: Path | None = None
        self._result_path: Path | None = None
        self._traj_meta_path: Path | None = None

        self._browser: BrowserEnv | None = None
        self._last_obs: dict[str, Any] | None = None

        self.state = EnvState.INIT_SUCCEEDED.value

    # ------------------------------------------------------------------
    # Protocol methods
    # ------------------------------------------------------------------

    async def make(self, session_id: str) -> dict[str, Any]:
        self._session_id = session_id
        run_root = Path(self.config.trajectory_root)
        task_root = run_root / self.config.task_id / session_id
        self._trajectory_dir = task_root / "trajectory"
        self._trajectory_dir.mkdir(parents=True, exist_ok=True)
        self._result_path = task_root / "result.json"
        self._traj_meta_path = task_root / "trajectory.json"
        return {"session": {"session_id": session_id}}

    async def reset(self, reset_config: OnlineMind2WebMolmoResetConfig) -> tuple[Any, dict[str, Any]]:
        self._step_idx = 0
        self._is_done = False
        self._success = False
        self._last_reward = 0.0
        self._consecutive_format_errors = 0
        self._any_format_error = False
        self._past_actions = []
        self._final_result_response = ""
        self._cursor_xy = (
            self.config.viewport_width / 2.0,
            self.config.viewport_height / 2.0,
        )

        start_url = reset_config.start_url if reset_config else None
        start_url = start_url or self.config.website
        start_url = self._normalize_url(start_url)

        # Tear down any leftover browser from a prior reset on the same session.
        if self._browser is not None:
            try:
                await asyncio.to_thread(self._browser.close)
            except Exception:
                pass
            self._browser = None

        # Construct + reset the molmoweb local browser synchronously in a thread.
        self._browser = await asyncio.to_thread(self._launch_browser, start_url)
        obs = await asyncio.to_thread(self._browser._get_obs)
        self._last_obs = obs

        # Save the reset screenshot as step 0 so WebJudge has the initial frame.
        await self._save_screenshot(obs["screenshot"], step_idx=0)

        info = self._build_info(actionable_text="", parse_error="", obs=obs, action_str="(reset)")
        self.state = EnvState.RESET_SUCCEEDED.value
        observation = self._observation_payload(obs)
        return observation, info

    async def step(self, action: TextResponse) -> tuple[Any, float, bool, dict[str, Any]]:
        if self._is_done:
            obs = self._last_obs or {}
            return self._observation_payload(obs), 0.0, True, self._build_info(
                actionable_text="", parse_error="already_done", obs=obs, action_str=""
            )

        if self._browser is None or self._last_obs is None:
            raise RuntimeError("step() called before reset()")

        screenshot = self._last_obs["screenshot"]

        # 1. Parse model output -> molmoweb action.
        action_obj, actionable_text, is_valid, parse_error, new_cursor = onlinem2w_molmo_projection(
            action.text, screenshot, self._cursor_xy, coord_space=self.config.prompt_variant
        )

        # 2. Pull any thought from the raw text (everything inside the last <think>...</think>).
        thought = self._extract_thought(action.text)

        action_str = action_obj.describe()  # e.g. "left click at (x=523, y=418)"
        terminating_keyword = ""

        if is_valid:
            # left_click_drag updates cursor only after successful execution; for now we
            # provisionally update from the parser (parser already considered cursor state).
            if not isinstance(action_obj, MouseDragAndDrop) and not isinstance(action_obj, MouseClick) and not isinstance(action_obj, MouseMove):
                # for non-cursor-moving actions we keep self._cursor_xy
                pass
            self._cursor_xy = new_cursor

            # 3. Execute on Playwright (off-thread). Bounded by _SINGLE_STEP_TIMEOUT_S
            #    so a hung page can never block longer than that — on timeout we
            #    close + reopen the browser and let the model retry with a fresh
            #    page state on the next turn.
            try:
                next_obs = await asyncio.wait_for(
                    asyncio.to_thread(self._browser.step, action_obj),
                    timeout=_SINGLE_STEP_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "browser.step timed out after %ss, reopening browser",
                    _SINGLE_STEP_TIMEOUT_S,
                )
                recover_url = (self._last_obs or {}).get("url") or self.config.website
                recover_url = self._normalize_url(recover_url)
                # asyncio.wait_for can't cancel the sync Playwright call still
                # running in the threadpool thread, but SimpleEnv.close stops
                # the playwright process — which kills chromium and unblocks
                # the leaked thread cleanly. close() is idempotent/try-wrapped.
                try:
                    await asyncio.to_thread(self._browser.close)
                except Exception:
                    logger.exception("browser.close after timeout failed (ignored)")
                try:
                    self._browser = await asyncio.to_thread(self._launch_browser, recover_url)
                    next_obs = await asyncio.to_thread(self._browser._get_obs)
                except Exception as relaunch_exc:
                    # Reopen failed — keep the old obs, mark the error, let the
                    # episode keep running. Subsequent steps will likely also
                    # fail until max_steps triggers WebJudge to wrap things up.
                    logger.exception("browser reopen after timeout failed")
                    next_obs = dict(self._last_obs or {})
                    next_obs["last_action_error"] = f"browser_reopen_failed: {relaunch_exc}"
                else:
                    next_obs["last_action_error"] = "browser_action_timeout_90s_reopened"
                # Surface the timeout to the model via info['error']. This is
                # the one infra signal we DO want the model to see, since it's
                # actionable ("change strategy") just like a parse_error.
                parse_error = "browser_action_timeout"
            except Exception as exec_exc:
                # Browser-level error: keep going with the previous obs and a synthetic error.
                logger.exception("browser.step crashed")
                next_obs = dict(self._last_obs)
                next_obs["last_action_error"] = f"browser_crash: {exec_exc}"
        else:
            # Parse failure: keep the old observation unchanged.
            next_obs = dict(self._last_obs)
            next_obs["last_action_error"] = f"parse_error: {parse_error}"

        # 4. Detect terminating actions (terminate/answer => SendMsgToUser with [EXIT]/[ANSWER]).
        is_terminate = False
        if is_valid and isinstance(action_obj, SendMsgToUser):
            for kw in _TERMINATE_KEYWORDS:
                if kw in action_obj.msg:
                    is_terminate = True
                    terminating_keyword = kw
                    if kw == "[ANSWER]":
                        # Strip the "[ANSWER] " prefix when storing as the final answer.
                        self._final_result_response = action_obj.msg[len(kw):].strip()
                    else:
                        self._final_result_response = action_obj.msg
                    break

        # 5. Record this step.
        self._step_idx += 1
        self._past_actions.append({
            "index": self._step_idx,
            "thought": thought,
            "action_str": action_str,
            "is_valid": is_valid,
            "parse_error": parse_error,
            "actionable_text": actionable_text,
        })
        self._last_obs = next_obs

        # Update format-error bookkeeping from THIS step's parse validity.
        # Keyed on projection `is_valid` (model-side parse), so a browser
        # timeout/crash — where is_valid stays 1 but parse_error is overwritten
        # with an infra code — never counts as a format error.
        if is_valid:
            self._consecutive_format_errors = 0
        else:
            self._consecutive_format_errors += 1
            self._any_format_error = True

        # 6. Persist screenshot + trajectory.json.
        await self._save_screenshot(next_obs["screenshot"], step_idx=self._step_idx)
        await self._dump_trajectory_json()

        # 7. Determine done + reward (OpenWebRL-style gated reward).
        #    Emit a single nonzero reward at the terminal step only; all
        #    non-terminal steps stay 0.0, so verl_post_process's sum-of-io_pair
        #    rewards equals this terminal R and is assigned to every turn
        #    (== MM-GRPO trajectory-level reward).
        cfg = self.config
        is_max_step = self._step_idx >= cfg.max_steps
        format_error_terminate = (
            cfg.max_consecutive_format_errors > 0
            and self._consecutive_format_errors >= cfg.max_consecutive_format_errors
        )
        reward = 0.0
        done = False
        terminate_reason = ""
        result_meta: dict[str, Any] = {}
        judge_error: str = ""
        drop_trajectory = False
        drop_reason = ""

        if format_error_terminate:
            # Repeated consecutive format errors -> negative reward, no judge.
            done = True
            self._is_done = True
            self._success = False
            terminate_reason = "format_error_failed"
            reward = float(cfg.format_error_penalty)
            result_meta = {
                "predicted_label": 0,
                "judge_response": (
                    f"[skipped] format_error_failed after "
                    f"{self._consecutive_format_errors} consecutive parse errors"
                ),
            }
        elif is_terminate or is_max_step:
            done = True
            self._is_done = True
            if is_terminate:
                terminate_reason = "answer" if terminating_keyword == "[ANSWER]" else "terminate"
            else:
                terminate_reason = "max_steps"

            gate_failed = self._format_gate_failed(is_valid_terminal=bool(is_valid))
            skip_reason = self._judge_skip_reason(is_terminate=is_terminate, is_max_step=is_max_step)

            if gate_failed:
                self._success = False
                reward = 0.0
                result_meta = {
                    "predicted_label": 0,
                    "judge_response": f"[skipped] format_gating={cfg.format_gating} failed",
                }
            elif skip_reason:
                self._success = False
                reward = 0.0
                result_meta = {
                    "predicted_label": 0,
                    "judge_response": f"[skipped] {skip_reason}",
                }
            else:
                try:
                    judge_label, result_meta = await asyncio.wait_for(
                        self._evaluate(cfg.reward_mode),
                        timeout=cfg.judge_timeout_secs,
                    )
                    self._success = bool(judge_label)
                    reward = 1.0 if self._success else 0.0
                except Exception as judge_exc:  # incl. asyncio.TimeoutError
                    logger.exception("judge (%s) failed", cfg.reward_mode)
                    self._success = False
                    reward = 0.0
                    judge_error = f"{type(judge_exc).__name__}: {judge_exc}"
                    result_meta = {
                        "predicted_label": 0,
                        "judge_response": f"[error] {judge_exc}",
                    }
                    if cfg.drop_on_judge_failure:
                        drop_trajectory = True
                        drop_reason = judge_error

        await self._write_result_json(
            final_result_response=self._final_result_response,
            terminate_reason=terminate_reason,
            judge_mode=cfg.reward_mode,
            **result_meta,
        )

        info = self._build_info(
            actionable_text=actionable_text,
            parse_error=parse_error,
            obs=next_obs,
            action_str=action_str,
            terminating_keyword=terminating_keyword,
            is_valid=bool(is_valid),
            judge_error=judge_error,
            terminate_reason=terminate_reason,
            drop_trajectory=drop_trajectory,
            drop_reason=drop_reason,
        )
        self._last_reward = reward
        self.state = EnvState.STEP_SUCCEEDED.value

        observation = self._observation_payload(next_obs)
        return observation, reward, done, info

    async def close(self) -> None:
        if self._browser is not None:
            try:
                await asyncio.to_thread(self._browser.close)
            except Exception:
                logger.exception("Browser close failed")
        self._browser = None
        self.state = EnvState.CLOSE_SUCCEEDED.value

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _launch_browser(self, start_url: str) -> BrowserEnv:
        """Sync helper: build the browser env (local or Browserbase) + reset it.

        Called from reset() and from step()'s timeout recovery path. Lifted out
        of reset() so the timeout-then-reopen flow can reuse the exact same
        construction logic (backend choice, proxy creds, viewport,
        robust_navigation toggle).
        """
        if self.config.browser_backend == "browserbase":
            # Browserbase cloud browser: hosted Chromium + stealth + CAPTCHA
            # solving. Residential proxies are OFF unless browserbase_proxies is
            # explicitly set (they are billed per-GB and very expensive). The
            # local proxy_* fields are ignored on this path (mutually exclusive —
            # enforced by OnlineMind2WebMolmoEnvConfig's validator).
            be: BrowserEnv = BrowserbaseEnv(
                start_url=start_url,
                goal=self.config.task_description,
                viewport_width=self.config.viewport_width,
                viewport_height=self.config.viewport_height,
                extract_axtree=False,
                api_key=self.config.browserbase_api_key,
                project_id=self.config.browserbase_project_id,
                robust_navigation=self.config.robust_navigation,
                use_proxies=self.config.browserbase_proxies,
            )
        elif self.config.browser_backend == "browseruse":
            # browser-use Cloud hosted Chromium over CDP. Residential proxy is a
            # paid add-on and OFF unless browseruse_proxies is set. Local proxy_*
            # fields are ignored (mutually exclusive — enforced by the validator).
            be = BrowseruseEnv(
                start_url=start_url,
                goal=self.config.task_description,
                viewport_width=self.config.viewport_width,
                viewport_height=self.config.viewport_height,
                extract_axtree=False,
                api_key=self.config.browseruse_api_key,
                robust_navigation=self.config.robust_navigation,
                use_proxies=self.config.browseruse_proxies,
                proxy_country_code=self.config.browseruse_proxy_country,
                cdp_url=self.config.browseruse_cdp_url,
            )
        else:
            be = SimpleEnv(
                start_url=start_url,
                goal=self.config.task_description,
                viewport_width=self.config.viewport_width,
                viewport_height=self.config.viewport_height,
                extract_axtree=False,
                proxy_server=self.config.proxy_server,
                proxy_username=self.config.proxy_username,
                proxy_password=self.config.proxy_password,
            )
            # robust_navigation is honoured by BrowserEnv.reset() via self.robust_navigation
            be.robust_navigation = self.config.robust_navigation
        be.reset()
        return be

    @staticmethod
    def _normalize_url(maybe_url: str) -> str:
        if maybe_url.startswith("http://") or maybe_url.startswith("https://"):
            return maybe_url
        return f"https://{maybe_url}"

    @staticmethod
    def _extract_thought(action_text: str) -> str:
        end = action_text.rfind("</think>")
        if end == -1:
            return ""
        start = action_text.rfind("<think>", 0, end)
        if start == -1:
            return ""
        return action_text[start + len("<think>"):end].strip()

    def _observation_payload(self, obs: dict[str, Any]):
        if self.config.return_screenshot and "screenshot" in obs:
            return obs["screenshot"]
        return obs.get("url", "")

    def _build_info(
        self,
        actionable_text: str,
        parse_error: str,
        obs: dict[str, Any],
        action_str: str,
        terminating_keyword: str = "",
        is_valid: bool = True,
        judge_error: str = "",
        terminate_reason: str = "",
        drop_trajectory: bool = False,
        drop_reason: str = "",
    ) -> dict[str, Any]:
        url = obs.get("url", "") if obs else ""
        title = ""
        if obs and obs.get("open_pages_titles") and obs.get("active_page_index"):
            try:
                idx = int(obs["active_page_index"][0])
                title = obs["open_pages_titles"][idx]
            except Exception:
                pass

        raw_obs = (
            f"URL: {url}\n"
            f"Title: {title}\n"
            f"Step: {self._step_idx}/{self.config.max_steps}"
        )

        # Pick the prompt set (system + output instructions) for the configured
        # coordinate-space variant ("qwen" 1000-grid / "kimi" normalized [0,1]).
        # This is the SAME variant fed to projection's coord scaling in step(),
        # so prompt wording and pixel math always agree.
        prompt_set = get_prompt_set(self.config.prompt_variant)

        # Inject task into the system prompt so the model sees it every turn
        # without us having to repeat it in each user message. Using f-string
        # concat (rather than .format(...)) avoids having to escape all the
        # literal `{...}` JSON examples in the prompt body.
        system_inst = f"# TASK\n{self.config.task_description}\n\n{prompt_set['system_instruction']}"

        # Only surface model-side mistakes (parse errors) to the agent via
        # `info['error']` — never browser/network/judge infra errors. The
        # infra signals stay in `info['parse_error']` / `judge_error` /
        # obs['last_action_error'] for offline debugging only.
        error_for_model = parse_error or ""

        return {
            "actionable_text": actionable_text,
            "raw_obs": raw_obs,
            "url": url,
            "title": title,
            "step_idx": self._step_idx,
            "max_steps": self.config.max_steps,
            "trajectory_dir": str(self._trajectory_dir) if self._trajectory_dir else "",
            "result_path": str(self._result_path) if self._result_path else "",
            "is_valid": is_valid,
            "parse_error": parse_error,
            "error": error_for_model,
            "terminating_keyword": terminating_keyword,
            "last_action_str": action_str,
            "judge_error": judge_error,
            "terminate_reason": terminate_reason,
            # Trainer-side signal: when True, verl_post_process drops this whole
            # trajectory (subject to a GRPO group-degeneracy guard). Only set on
            # judge failure when drop_on_judge_failure=True.
            "drop_trajectory": drop_trajectory,
            "drop_reason": drop_reason,
            "prompts": {
                "default": {
                    "system_inst": system_inst,
                    "output_inst": prompt_set["output_instruction"],
                    "output_inst_for_thinking_model": prompt_set["output_instruction_for_thinking_model"],
                }
            },
        }

    def _screenshot_path(self, step_idx: int) -> Path:
        assert self._trajectory_dir is not None
        return self._trajectory_dir / f"{step_idx:04d}.png"

    async def _save_screenshot(self, screenshot: np.ndarray, step_idx: int) -> None:
        if screenshot is None or self._trajectory_dir is None:
            return
        path = self._screenshot_path(step_idx)

        def _do():
            Image.fromarray(screenshot).save(path, format="PNG")

        await asyncio.to_thread(_do)

    async def _dump_trajectory_json(self) -> None:
        if self._traj_meta_path is None:
            return
        payload = {
            str(a["index"]): {
                "thought": a["thought"],
                "action_str": a["action_str"],
                "is_valid": a["is_valid"],
                "parse_error": a["parse_error"],
                "actionable_text": a["actionable_text"],
            }
            for a in self._past_actions
        }

        def _do():
            self._traj_meta_path.write_text(json.dumps(payload, indent=2))

        await asyncio.to_thread(_do)

    async def _write_result_json(
        self,
        final_result_response: str = "",
        predicted_label: int | None = None,
        image_judge_record: list | None = None,
        key_points: str | None = None,
        judge_response: str | None = None,
        error: str = "",
        terminate_reason: str = "",
        judge_mode: str | None = None,
    ) -> None:
        if self._result_path is None or self._trajectory_dir is None:
            return

        image_paths = sorted(str(p) for p in self._trajectory_dir.glob("*.png"))
        action_history = [a["action_str"] for a in self._past_actions]

        payload: dict[str, Any] = {
            "task_id": self.config.task_id,
            "task": self.config.task_description,
            "website": self.config.website,
            "reference_length": self.config.reference_length,
            "action_history": action_history,
            "final_result_response": final_result_response,
            "input_image_paths": image_paths,
            # Records which judge protocol produced the reward so offline tooling
            # can tell webjudge / agenttrek / action-history runs apart.
            "judge_mode": judge_mode or self.config.reward_mode,
            "terminate_reason": terminate_reason,
            "error": error,
        }
        if predicted_label is not None:
            payload["predicted_label"] = int(predicted_label)
        if image_judge_record is not None:
            payload["image_judge_record"] = image_judge_record
        if key_points is not None:
            payload["key_points"] = key_points
        if judge_response is not None:
            payload["judge_response"] = judge_response

        def _do():
            self._result_path.write_text(json.dumps(payload, indent=2))

        await asyncio.to_thread(_do)

    # ------------------------------------------------------------------
    # Gated-reward helpers
    # ------------------------------------------------------------------

    def _format_gate_failed(self, is_valid_terminal: bool) -> bool:
        """Whether the trajectory-level format gate fails (-> R=0).

        "consecutive" (default): never fails here (only the consecutive-error
        penalty fires, in step()). "terminal": the terminal step must itself be
        format-valid. "strict": any format-invalid turn fails the gate.
        """
        mode = self.config.format_gating
        if mode == "strict":
            return self._any_format_error
        if mode == "terminal":
            return not is_valid_terminal
        return False

    def _judge_skip_reason(self, is_terminate: bool, is_max_step: bool) -> str:
        """Return a non-empty reason string if the judge should be skipped (J=0).

        Mirrors OpenWebRL's "judge only on completed episodes / when a final
        answer exists", expressed via THIS env's terminal signals: a `terminate`
        /`answer` action is "done"; `_final_result_response` is the final answer.
        """
        cfg = self.config
        if cfg.judge_requires_done and is_max_step and not is_terminate:
            return "max_steps_no_done"
        if cfg.judge_requires_final_answer and not self._final_result_response:
            return "no_final_answer"
        return ""

    def _build_judge_engine(self) -> OpenaiEngine:
        api_key = self.config.eval_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("judge requires eval_api_key or OPENAI_API_KEY env var")
        base_url = self.config.eval_base_url or os.getenv("OPENAI_BASE_URL")
        return OpenaiEngine(
            model=self.config.eval_model,
            api_key=api_key,
            base_url=base_url,
        )

    async def _evaluate(self, reward_mode: str) -> tuple[int, dict[str, Any]]:
        """Run the configured judge and return (label, result_meta).

        result_meta is spread into _write_result_json (predicted_label /
        judge_response and, for webjudge, image_judge_record / key_points).
        """
        if reward_mode == "webjudge":
            label, record, key_points, judge_response = await self._evaluate_with_webjudge()
            return label, {
                "predicted_label": label,
                "image_judge_record": record,
                "key_points": key_points,
                "judge_response": judge_response,
            }
        if reward_mode == "agenttrek":
            return await self._evaluate_agenttrek()
        if reward_mode == "openwebrl_actionhistory":
            return await self._evaluate_actionhistory()
        raise ValueError(f"unknown reward_mode: {reward_mode!r}")

    async def _evaluate_agenttrek(self) -> tuple[int, dict[str, Any]]:
        # Lazy import (module lives in molmoweb's judges package, on PYTHONPATH).
        from benchmarks.judges.agenttrek_online_mind2web import (
            AgentTrek_Online_Mind2Web_eval,
        )

        assert self._trajectory_dir is not None
        model = self._build_judge_engine()
        images_path = sorted(str(p) for p in self._trajectory_dir.glob("*.png"))
        label, judge_response = await AgentTrek_Online_Mind2Web_eval(
            task=self.config.task_description,
            past_actions=self._past_actions,
            images_path=images_path,
            model=model,
        )
        return label, {"predicted_label": label, "judge_response": judge_response}

    async def _evaluate_actionhistory(self) -> tuple[int, dict[str, Any]]:
        from benchmarks.judges.webjudge_action_history import (
            WebJudge_ActionHistory_eval,
        )

        assert self._trajectory_dir is not None
        model = self._build_judge_engine()
        images_path = sorted(str(p) for p in self._trajectory_dir.glob("*.png"))
        label, judge_response = await WebJudge_ActionHistory_eval(
            task=self.config.task_description,
            past_actions=self._past_actions,
            final_answer=self._final_result_response,
            images_path=images_path,
            model=model,
            max_imgs=self.config.judge_max_attached_imgs,
        )
        return label, {"predicted_label": label, "judge_response": judge_response}

    async def _evaluate_with_webjudge(self) -> tuple[int, list, str, str]:
        assert self._trajectory_dir is not None

        model = self._build_judge_engine()

        images_path = sorted(str(p) for p in self._trajectory_dir.glob("*.png"))
        last_actions = [a["action_str"] for a in self._past_actions]

        messages, _text, _system_msg, record, key_points = await WebJudge_Online_Mind2Web_eval(
            task=self.config.task_description,
            last_actions=last_actions,
            images_path=images_path,
            model=model,
            score_threshold=self.config.score_threshold,
        )

        # The judge model's final call is sync; offload to thread so we don't block.
        responses = await asyncio.to_thread(model.generate, messages)
        judge_response = responses[0] if responses else ""

        try:
            success = "success" in judge_response.lower().split("status:")[1]
        except Exception:
            success = False

        return (1 if success else 0), record, key_points, judge_response
