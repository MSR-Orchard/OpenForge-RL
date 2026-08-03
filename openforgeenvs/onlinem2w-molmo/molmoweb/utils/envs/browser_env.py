"""
Browser environments for web agent evaluation.

Two concrete implementations:
  - BrowserbaseEnv: connects to Browserbase (cloud, stealth proxies, CAPTCHA solving)
  - LocalBrowserEnv: launches a local Chromium (headless or headed, no proxies)

Both share the same interface:
  env = BrowserbaseEnv(start_url=..., goal=...)  # or LocalBrowserEnv(...)
  obs, info = env.reset()
  obs = env.step(action)
  env.close()

Observations always include a screenshot. The accessibility tree (axtree) and
extra_element_properties are added only when extract_axtree=True. The default
is extract_axtree=False (visual-only agents like molmo/kimi don't need it, and
extracting it is slow); pass extract_axtree=True to opt in.
"""
import asyncio
import atexit
import base64
import json
import logging
import os
import random
import threading
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timezone
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from agent.actions import ALL_ACTIONS, BrowserNav, MouseClick, SendMsgToUser
from utils.envs.action_executor import execute_action
from utils.axtree import extract_axtree, extract_screenshot, MarkingError, EXTRACT_OBS_MAX_TRIES

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Browser-use Cloud session leak guard.
#
# A browser-use Cloud session is billed (and counts against the account's max
# concurrent-session limit) until it is stopped. We stop sessions via the REST
# API DIRECTLY rather than the SDK: the SDK's client.browsers.stop() proved
# unreliable in production (sessions kept piling up -> HTTP 429 "Too many
# concurrent active sessions"). The verified working call is
#   PATCH {API_BASE}/browsers/{id}   body {"action": "stop"}
# (note: POST /browsers/{id}/stop returns 404). We keep a module-level registry
# of live (api_key, session_id) pairs and stop them ALL on process exit via
# atexit, which fires on normal interpreter shutdown, sys.exit, and uncaught
# exceptions. Under uvicorn (env_server.py) a SIGTERM from Kubernetes triggers
# uvicorn's graceful shutdown -> the FastAPI "shutdown" event (which also calls
# stop_all_browseruse_sessions) -> normal exit -> atexit. We deliberately do
# NOT install our own SIGTERM/SIGINT handlers: BrowseruseEnv is usually built
# inside a worker thread (asyncio.to_thread) where signal.signal() is illegal,
# and overriding uvicorn's handlers would break its graceful shutdown.
# SIGKILL cannot be caught, so the browser-use server-side session timeout
# (timeoutAt) remains the final backstop for hard kills.
# ---------------------------------------------------------------------------
_BROWSERUSE_API_BASE = os.getenv("BROWSERUSE_API_BASE", "https://api.browser-use.com/api/v3")
# Session TTL (minutes). browser-use auto-stops a session at startedAt+timeout.
# We bound it well below the 60-min default so that a session leaked by a forced
# exit (Ctrl+C race, kill -9, pod hard-delete — anything that skips close()/the
# shutdown hook) self-heals quickly instead of billing/holding a slot for an
# hour. Keep it ABOVE the longest expected rollout so it never kills a live task.
_BROWSERUSE_SESSION_TIMEOUT_MIN = int(os.getenv("BROWSERUSE_SESSION_TIMEOUT_MIN", "20"))
# Pin the cloud browser's layout viewport to our configured size (orchard-style)
# so the model + judge always see a fixed frame instead of browser-use's variable
# native geometry. browser-use Cloud v3 honors browserScreenWidth/Height +
# allowResizing:false: innerWidth == width EXACTLY, innerHeight == height - ~212px
# (tab/URL chrome), DPR 1, and a genuine (non-rescaled) render. We add the chrome
# offset to the requested height so the usable innerHeight lands at the config.
# OFF by default -> existing (variable cloud geometry) behavior is byte-for-byte.
_BROWSERUSE_PIN_VIEWPORT = os.getenv("BROWSERUSE_PIN_VIEWPORT", "0").strip().lower() in {"1", "true", "yes", "on"}
_BROWSERUSE_CHROME_HEIGHT_PX = int(os.getenv("BROWSERUSE_CHROME_HEIGHT_PX", "212"))
_LIVE_BROWSERUSE_SESSIONS: dict[int, tuple[str, str]] = {}
_LIVE_BROWSERUSE_LOCK = threading.Lock()
_BROWSERUSE_CLEANUP_REGISTERED = False


def stop_browseruse_session_rest(api_key: str, session_id: str, *, timeout: float = 10.0) -> bool:
    """Stop a browser-use Cloud session via the REST API (PATCH .../browsers/{id}
    {"action":"stop"}). Returns True on success. Stdlib-only (urllib) so it works
    regardless of the installed SDK version. Best-effort: logs and returns False
    on any failure."""
    if not api_key or not session_id:
        return False
    import urllib.request
    import urllib.error

    url = f"{_BROWSERUSE_API_BASE}/browsers/{session_id}"
    body = json.dumps({"action": "stop"}).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="PATCH",
        headers={"X-Browser-Use-API-Key": api_key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read().decode()
        status = None
        try:
            status = json.loads(payload).get("status")
        except Exception:
            pass
        logger.info("stopped browseruse session %s (status=%s)", session_id, status)
        return True
    except Exception as e:
        logger.warning("REST stop failed for browseruse session %s: %s", session_id, e)
        return False


def create_browseruse_session_rest(
    api_key: str,
    *,
    proxy_off: bool = True,
    proxy_country_code: str | None = None,
    timeout_min: int | None = None,
    screen_width: int | None = None,
    screen_height: int | None = None,
    request_timeout: float = 90.0,
) -> tuple[str, str]:
    """Create a browser-use Cloud session via REST. Returns (session_id, cdp_url).

    Stdlib-only (urllib), no SDK dependency. Proxy semantics mirror the docs:
      - proxy_off=True            -> proxyCountryCode: null  (residential proxy OFF)
      - proxy_off=False + country -> proxyCountryCode: <country>
      - proxy_off=False, no country -> omit  (Cloud default = US proxy ON)
    timeout_min sets the server-side session TTL (minutes) so a leaked session
    auto-stops; omitted -> browser-use default (60 min).

    Robustness: at iteration start an RL rollout may try to open
    train_batch_size*group_size sessions near-simultaneously against ONE
    account (200-concurrent cap). A single POST with no retry turns a transient
    429 ("too many concurrent active sessions") / 5xx / socket timeout into a
    failed reset -> failed trajectory. We therefore (1) add a small initial
    jitter to de-synchronize the burst and (2) retry on 429/5xx/timeout with
    bounded exponential backoff. Non-retryable client errors (400/401/403) fail
    fast. Tunable: BROWSERUSE_CREATE_MAX_RETRIES (default 5),
    BROWSERUSE_CREATE_BACKOFF_BASE (default 2.0s).
    """
    if not api_key:
        raise ValueError("BROWSERUSE_API_KEY required (or pass cdp_url / set BROWSERUSE_CDP_URL)")
    import urllib.error
    import urllib.request

    body: dict = {}
    if proxy_off:
        body["proxyCountryCode"] = None
    elif proxy_country_code:
        body["proxyCountryCode"] = proxy_country_code
    if timeout_min:
        body["timeout"] = int(timeout_min)
    if screen_width and screen_height:
        # Pin the cloud layout viewport (browser-use Cloud v3 POST /api/v3/browsers):
        # innerWidth == screen_width exactly, innerHeight == screen_height - ~212px
        # chrome, DPR 1, genuine (non-rescaled) render. allowResizing=false keeps it
        # fixed (and is stealthier). See _BROWSERUSE_PIN_VIEWPORT.
        body["browserScreenWidth"] = int(screen_width)
        body["browserScreenHeight"] = int(screen_height)
        body["allowResizing"] = False
    payload = json.dumps(body).encode()

    max_retries = int(os.getenv("BROWSERUSE_CREATE_MAX_RETRIES", "5"))
    backoff_base = float(os.getenv("BROWSERUSE_CREATE_BACKOFF_BASE", "2.0"))
    retryable_status = {429, 500, 502, 503, 504}

    # Initial jitter spreads the iteration-start burst of session creates so we
    # don't slam the account-wide concurrent-session cap all at once.
    time.sleep(random.uniform(0.0, 3.0))

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            f"{_BROWSERUSE_API_BASE}/browsers",
            data=payload,
            method="POST",
            headers={"X-Browser-Use-API-Key": api_key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=request_timeout) as resp:
                data = json.loads(resp.read().decode())
            session_id = data.get("id")
            cdp_url = data.get("cdpUrl") or data.get("cdp_url")
            if not session_id or not cdp_url:
                raise ValueError(f"browser-use create returned no id/cdp_url: {data!r}")
            return session_id, cdp_url
        except urllib.error.HTTPError as e:
            last_exc = e
            # Fail fast on non-retryable client errors (bad request / auth).
            if e.code not in retryable_status:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_exc = e  # transient network / socket timeout -> retry

        if attempt >= max_retries:
            break
        sleep_s = min(backoff_base * (2 ** attempt), 30.0) + random.uniform(0.0, 1.0)
        logger.warning(
            "browseruse session create failed (attempt %d/%d): %s; retrying in %.1fs",
            attempt + 1, max_retries + 1, last_exc, sleep_s,
        )
        time.sleep(sleep_s)

    raise RuntimeError(
        f"browseruse session create failed after {max_retries + 1} attempts: {last_exc}"
    )


def _register_browseruse_session(env_key: int, api_key: str, session_id: str) -> None:
    with _LIVE_BROWSERUSE_LOCK:
        _LIVE_BROWSERUSE_SESSIONS[env_key] = (api_key, session_id)


def _unregister_browseruse_session(env_key: int) -> None:
    with _LIVE_BROWSERUSE_LOCK:
        _LIVE_BROWSERUSE_SESSIONS.pop(env_key, None)


def stop_all_browseruse_sessions() -> int:
    """Stop every still-registered browser-use Cloud session via REST. Idempotent
    and exception-safe; returns the number of sessions we attempted to stop."""
    with _LIVE_BROWSERUSE_LOCK:
        entries = list(_LIVE_BROWSERUSE_SESSIONS.items())
        _LIVE_BROWSERUSE_SESSIONS.clear()
    for env_key, (api_key, session_id) in entries:
        stop_browseruse_session_rest(api_key, session_id)
    return len(entries)


def _ensure_browseruse_cleanup_registered() -> None:
    """Register the atexit leak-guard once. Safe to call from any thread."""
    global _BROWSERUSE_CLEANUP_REGISTERED
    with _LIVE_BROWSERUSE_LOCK:
        if _BROWSERUSE_CLEANUP_REGISTERED:
            return
        _BROWSERUSE_CLEANUP_REGISTERED = True
    atexit.register(stop_all_browseruse_sessions)


def _start_playwright():
    asyncio._set_running_loop(None)
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    return sync_playwright().start()


def _wait_ready(page, timeout_ms: int = 10000):
    try:
        page.wait_for_load_state("networkidle", timeout=timeout_ms)
        return
    except PlaywrightTimeoutError:
        pass
    try:
        page.wait_for_load_state("load", timeout=timeout_ms)
    except PlaywrightTimeoutError:
        pass


def _take_screenshot(page) -> np.ndarray:
    try:
        cdp = page.context.new_cdp_session(page)
        result = cdp.send("Page.captureScreenshot", {"format": "png"})
        cdp.detach()
        raw = base64.b64decode(result["data"])
    except Exception:
        raw = page.screenshot(timeout=10000, animations="disabled")
    return np.array(Image.open(BytesIO(raw)).convert("RGB"))


class BrowserEnv(ABC):
    """Base browser environment."""

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        robust_navigation: bool = False,
    ):
        self.start_url = start_url
        self.goal = goal
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.extract_axtree = extract_axtree
        self.robust_navigation = robust_navigation

        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.last_action_error = ""
        self.step_count = 0

    @abstractmethod
    def _launch(self):
        """Launch browser and set self.playwright, self.browser, self.context, self.page."""

    def reset(self, start_url: str | None = None, goal: str | None = None) -> tuple[dict, dict]:
        if start_url is not None:
            self.start_url = start_url
        if goal is not None:
            self.goal = goal

        self.close()
        self._launch()

        # set_viewport_size over a CDP-connected cloud browser only RESCALES the
        # screenshot (it does not change the real layout viewport) -> would desync the
        # frame from the CSS click space. Skip it when the cloud viewport was pinned at
        # session-create (BrowseruseEnv with _pin_viewport). All other backends unchanged.
        if not getattr(self, "_pin_viewport", False):
            self.page.set_viewport_size({"width": self.viewport_width, "height": self.viewport_height})
        self.page.set_default_timeout(120000)

        self.goal = self._navigate_to_start(self.start_url, self.goal)

        _wait_ready(self.page)
        self.last_action_error = ""
        self.step_count = 0

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _navigate_to_start(self, url: str, goal: str) -> str:
        """Navigate to start_url with fallbacks. Returns (possibly modified) goal."""
        if not self.robust_navigation:
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal

        # Attempt 1: direct goto
        try:
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal
        except Exception as e:
            logger.warning(f"goto failed for {url}: {e}")

        # Attempt 2: warm up via bing.com then retry. Establishing a real
        # HTTP/2 connection first helps with sites that reject cold connections
        # from automated browsers.
        try:
            logger.info(f"Warming up via bing.com before retrying {url}")
            self.page.goto("https://www.bing.com/", timeout=30000, wait_until="domcontentloaded")
            time.sleep(2)
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal
        except Exception as e:
            logger.warning(f"Bing warmup + goto failed for {url}: {e}")

        # Both attempts failed -- let the agent navigate there itself
        logger.warning(f"All navigation attempts failed for {url}. Agent will navigate manually.")
        return f"First, navigate to {url}\n\n{goal}"

    def step(self, action: ALL_ACTIONS) -> dict:
        self.step_count += 1

        new_page = self._execute_with_tab_detection(action)
        if new_page:
            self.page = new_page

        # 1. Wait for JS events / callbacks to fire
        time.sleep(0.5)
        # 2. Wait for domcontentloaded on ALL open pages and frames
        for p in self.context.pages:
            try:
                p.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            for frame in p.frames:
                try:
                    frame.wait_for_load_state("domcontentloaded", timeout=3000)
                except Exception:
                    pass
        # 3. Final domcontentloaded on active page + extra buffer
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        time.sleep(0.5)

        return self._get_obs()

    def _execute_with_tab_detection(self, action: ALL_ACTIONS):
        """Execute action, detecting if it opens a new tab."""
        might_open_tab = isinstance(action, MouseClick) or (
            isinstance(action, BrowserNav) and action.nav_type == "new_tab"
        )

        new_page = None
        if might_open_tab:
            try:
                with self.context.expect_page(timeout=2000) as new_page_info:
                    success, error = execute_action(self.page, action)
                new_page = new_page_info.value
                try:
                    new_page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                new_page.bring_to_front()
            except PlaywrightTimeoutError:
                new_page = None
        else:
            success, error = execute_action(self.page, action)

            if isinstance(action, BrowserNav) and action.nav_type == "tab_focus":
                pages = self.context.pages
                if 0 <= action.index < len(pages):
                    new_page = pages[action.index]

        self.last_action_error = error if not success else ""
        return new_page

    def _get_obs(self) -> dict[str, Any]:
        screenshot = _take_screenshot(self.page)

        obs = {
            "screenshot": screenshot,
            "url": self.page.url,
            "goal": self.goal,
            "open_pages_titles": [],
            "open_pages_urls": [],
            "active_page_index": [0],
            "last_action_error": self.last_action_error,
            "axtree_object": {},
            "extra_element_properties": {},
        }

        for i, p in enumerate(self.context.pages):
            try:
                obs["open_pages_titles"].append(p.title())
                obs["open_pages_urls"].append(p.url)
                if p == self.page:
                    obs["active_page_index"] = [i]
            except Exception:
                obs["open_pages_titles"].append("Unknown")
                obs["open_pages_urls"].append("")

        if self.extract_axtree:
            for retries in reversed(range(EXTRACT_OBS_MAX_TRIES)):
                try:
                    axtree, extra = extract_axtree(self.page, lenient=(retries == 0))
                    obs["axtree_object"] = axtree
                    obs["extra_element_properties"] = extra
                    break
                except (MarkingError, Exception) as e:
                    if retries > 0:
                        logger.debug(f"AXTree extraction retry ({retries} left): {e}")
                        time.sleep(0.5)
                    else:
                        logger.warning(f"AXTree extraction failed after all retries: {e}")

        return obs

    @abstractmethod
    def _get_info(self) -> dict[str, Any]:
        """Return env-specific info dict."""

    def close(self):
        try:
            if self.browser:
                self.browser.close()
        except Exception:
            pass
        try:
            if self.playwright:
                self.playwright.stop()
        except Exception:
            pass
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None


class BrowserbaseEnv(BrowserEnv):
    """Browser environment using Browserbase (cloud, stealth, CAPTCHA solving)."""

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        api_key: str | None = None,
        project_id: str | None = None,
        native_polyfill: bool = False,
        advanced_stealth: bool = False,
        robust_navigation: bool = False,
        use_proxies: bool = False,
    ):
        super().__init__(start_url, goal, viewport_width, viewport_height, extract_axtree, robust_navigation)
        self.api_key = api_key or os.getenv("BROWSERBASE_API_KEY")
        self.project_id = project_id or os.getenv("BROWSERBASE_PROJECT_ID")
        self.native_polyfill = native_polyfill
        # Browserbase residential proxies are billed per-GB and are VERY
        # expensive. Default OFF — Browserbase's hosted Chromium + basic stealth
        # + CAPTCHA solving already get past most anti-bot blocks without them.
        # Opt back in per-run via env config (browserbase_proxies=True) only when
        # a task genuinely needs a residential exit IP.
        self.use_proxies = use_proxies
        # advanced_stealth is an Enterprise-plan-only Browserbase feature;
        # requesting it on a non-Enterprise plan makes sessions.create() return
        # HTTP 403. Off by default — basic stealth + residential proxies +
        # CAPTCHA solving still apply without it.
        self.advanced_stealth = advanced_stealth
        self.bb = None
        self.bb_session = None

    def _launch(self):
        from browserbase import Browserbase

        if not self.api_key or not self.project_id:
            raise ValueError("BROWSERBASE_API_KEY and BROWSERBASE_PROJECT_ID required")

        self.bb = Browserbase(api_key=self.api_key)
        # Only send browser_settings keys that are actually set — advanced_stealth
        # is Enterprise-only (403 on lower tiers), so it is opt-in.
        browser_settings: dict = {}
        if self.advanced_stealth:
            browser_settings["advanced_stealth"] = True
        if self.native_polyfill:
            browser_settings["enableNativeSelectPolyfill"] = False
        create_kwargs: dict = {"project_id": self.project_id, "proxies": self.use_proxies}
        if browser_settings:
            create_kwargs["browser_settings"] = browser_settings
        self.bb_session = self.bb.sessions.create(**create_kwargs)
        logger.info(f"BB session: {self.bb_session.id}")

        self.playwright = _start_playwright()
        cdp_url = f"wss://connect.browserbase.com?sessionId={self.bb_session.id}&apiKey={self.api_key}"
        self.browser = self.playwright.chromium.connect_over_cdp(cdp_url)

        # Always use the Browserbase-provisioned default context and page.
        # Creating a new context bypasses Browserbase's built-in fingerprinting
        # and stealth configuration. contexts[0]/pages[0] are guaranteed to
        # exist after connect_over_cdp with a live Browserbase session.
        self.context = self.browser.contexts[0]
        self.page = self.context.pages[0]

        # listen for captcha solving events
        self.captcha_timeout_seconds = 30
        self.cur_captcha_events = []

        # Attach CAPTCHA listener to the initial page and auto-attach to all
        # future pages (new tabs, popups) so we never miss a CAPTCHA event.
        self._attach_captcha_listener(self.page)
        self.context.on("page", lambda p: self._attach_captcha_listener(p))

    def step(self, action: ALL_ACTIONS) -> dict:
        self.step_count += 1

        new_page = self._execute_with_tab_detection(action)
        if new_page:
            self.page = new_page

        # Wait for CAPTCHA solving to complete BEFORE any CDP/load-state
        # operations. The CAPTCHA is triggered by the action above, so we must
        # check after execution. Anti-bot systems like Kasada detect continued
        # automation (load-state polls, DOM queries) during the challenge.
        self._wait_for_captcha_if_needed()

        # Now safe to wait for page load
        for p in self.context.pages:
            try:
                p.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            for frame in p.frames:
                try:
                    frame.wait_for_load_state("domcontentloaded", timeout=3000)
                except Exception:
                    pass
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        time.sleep(0.5)

        return self._get_obs()

    def _attach_captcha_listener(self, page):
        """Attach a console listener to detect Browserbase CAPTCHA solving events."""

        def handle_console(msg):
            if msg.text == "browserbase-solving-started":
                print("🧩 CAPTCHA solving started")
                self.cur_captcha_events.append(
                    {
                        "event": "solving-started",
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
            elif msg.text == "browserbase-solving-finished":
                print("🔓 CAPTCHA solving finished")
                self.cur_captcha_events.append(
                    {
                        "event": "solving-finished",
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )

        try:
            page.on("console", handle_console)
        except Exception as e:
            print(f"❌ Could not attach CAPTCHA listener to page: {e}")

    def _wait_for_captcha_if_needed(self):
        """
        Check for and wait on CAPTCHA solving BEFORE any other page operations.

        Called immediately after action execution. Pauses ALL Playwright/CDP
        traffic while Browserbase's solver works, so anti-bot systems like
        Kasada don't detect continued automation during the challenge.

        Browserbase may fire many rapid solving-started/solving-finished pairs
        (multiple challenges, retries). We can't just check for ANY "finished"
        event — we must wait for the entire captcha storm to SETTLE (no new
        events for CAPTCHA_SETTLE_SECONDS) before resuming automation.
        """
        CAPTCHA_SETTLE_SECONDS = 3.0

        # Pump the event loop to flush any pending console events
        try:
            self.context.cookies()
        except Exception:
            pass

        # Grace period: give Browserbase time to detect the CAPTCHA and fire
        # the console event. Without this, the event may arrive after we've
        # already moved on, causing us to send CDP commands that disrupt the
        # solver. We check every 0.5s and break early if an event arrives.
        if not self.cur_captcha_events:
            for _ in range(3):
                time.sleep(0.5)
                try:
                    self.context.cookies()
                except Exception:
                    pass
                if self.cur_captcha_events:
                    break

        # No captcha activity detected — continue normally
        if not self.cur_captcha_events:
            return

        # Captcha activity detected — wait for it to FULLY settle.
        # We track the event count and wait until no new events have arrived
        # for CAPTCHA_SETTLE_SECONDS, AND the last event is "solving-finished".
        # This prevents resuming in the middle of rapid-fire captcha retries
        # where started/finished pairs accumulate but new challenges keep coming.
        print("⏳ CAPTCHA activity detected — pausing automation until fully settled...")
        start_time = time.time()
        last_event_count = len(self.cur_captcha_events)
        last_change_time = time.time()

        while time.time() - start_time < self.captcha_timeout_seconds:
            time.sleep(0.5)
            try:
                self.context.cookies()
            except Exception:
                pass

            current_count = len(self.cur_captcha_events)
            if current_count != last_event_count:
                # New events arrived — reset the settling timer
                last_event_count = current_count
                last_change_time = time.time()
                continue

            # Check if settled: no new events for CAPTCHA_SETTLE_SECONDS
            time_since_last = time.time() - last_change_time
            if time_since_last >= CAPTCHA_SETTLE_SECONDS:
                last_event = (
                    self.cur_captcha_events[-1].get("event", "")
                    if self.cur_captcha_events
                    else ""
                )
                if last_event == "solving-finished":
                    elapsed = time.time() - start_time
                    print(
                        f"✅ CAPTCHA settled in {elapsed:.1f}s "
                        f"({last_event_count} events) — resuming automation"
                    )
                    break
                # Last event is solving-started — solver still working, keep waiting
        else:
            print(
                f"🔒 Timeout: CAPTCHA not resolved within {self.captcha_timeout_seconds}s "
                f"({len(self.cur_captcha_events)} events seen)"
            )

        # Post-captcha: wait for redirect/page load to fully settle
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception:
            pass
        time.sleep(1.0)  # buffer for post-captcha navigation

        self.cur_captcha_events = []

    def _get_info(self) -> dict[str, Any]:
        info = {"bb_session_id": self.bb_session.id if self.bb_session else None}
        if self.bb and self.bb_session:
            try:
                debug = self.bb.sessions.debug(self.bb_session.id)
                if hasattr(debug, "pages") and debug.pages:
                    info["live_view_url"] = debug.pages[0].debugger_fullscreen_url
            except Exception:
                pass
        return info

    def close(self):
        if self.bb and self.bb_session:
            try:
                self.bb.sessions.update(self.bb_session.id, status="REQUEST_RELEASE")
            except Exception:
                pass
        super().close()
        self.bb = None
        self.bb_session = None


class BrowseruseEnv(BrowserEnv):
    """Browser environment using browser-use Cloud (hosted Chromium over CDP).

    Parallel to BrowserbaseEnv: provision a cloud browser session via the
    browser-use Cloud API, then drive it with Playwright over CDP. Reference:
    https://docs.browser-use.com/cloud/browser/playwright-puppeteer-selenium

    Two ways to connect:
      1. SDK path (default): create a session here and read its `cdp_url`.
      2. Direct CDP (escape hatch / API seam): pass `cdp_url` (or set
         BROWSERUSE_CDP_URL) to connect to an already-provisioned endpoint
         without any SDK call — lets you point at any CDP url, swap providers,
         or test without changing code.

    Residential proxy is a paid browser-use add-on; default OFF (mirrors the
    browserbase policy). Flip `use_proxies=True` (+ optional country) to opt in.
    """

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        api_key: str | None = None,
        robust_navigation: bool = False,
        use_proxies: bool = False,
        proxy_country_code: str | None = None,
        cdp_url: str | None = None,
        session_timeout_min: int | None = None,
    ):
        super().__init__(start_url, goal, viewport_width, viewport_height, extract_axtree, robust_navigation)
        self.api_key = api_key or os.getenv("BROWSERUSE_API_KEY") or os.getenv("BROWSER_USE_API_KEY")
        self.use_proxies = use_proxies
        self.proxy_country_code = proxy_country_code
        self.cdp_url = cdp_url or os.getenv("BROWSERUSE_CDP_URL")
        self.session_timeout_min = session_timeout_min or _BROWSERUSE_SESSION_TIMEOUT_MIN
        self.session_id: str | None = None
        # When set, pin the cloud viewport at session-create (see _create_session_cdp_url)
        # and SKIP the CDP set_viewport_size in BrowserEnv.reset (which would only rescale
        # the screenshot, desyncing it from the CSS click space).
        self._pin_viewport = _BROWSERUSE_PIN_VIEWPORT

    def _create_session_cdp_url(self) -> str:
        """Create a browser-use Cloud session (via REST) and return its CDP URL.

        We use the REST API directly (not the SDK) so we control: (1) the proxy
        switch — browser-use defaults a US residential proxy ON, disabled by
        proxyCountryCode=null; and (2) a bounded session TTL so a leaked session
        self-heals. https://docs.browser-use.com/cloud/browser/proxies
        """
        screen_args: dict[str, int] = {}
        if self._pin_viewport:
            # Request height + chrome offset so the usable innerHeight lands at the
            # configured viewport_height (width has no chrome -> innerWidth == width).
            screen_args = {
                "screen_width": self.viewport_width,
                "screen_height": self.viewport_height + _BROWSERUSE_CHROME_HEIGHT_PX,
            }
        self.session_id, cdp_url = create_browseruse_session_rest(
            self.api_key,
            proxy_off=not self.use_proxies,
            proxy_country_code=self.proxy_country_code,
            timeout_min=self.session_timeout_min,
            **screen_args,
        )
        # Register with the process-exit leak guard so the session is stopped
        # even if close() never runs (pod killed, /close never called, etc).
        _ensure_browseruse_cleanup_registered()
        _register_browseruse_session(id(self), self.api_key, self.session_id)
        return cdp_url

    def _launch(self):
        self.playwright = _start_playwright()
        cdp_url = self.cdp_url if self.cdp_url else self._create_session_cdp_url()
        logger.info(f"browser-use CDP connect: {cdp_url}")
        self.browser = self.playwright.chromium.connect_over_cdp(cdp_url)
        # Use the cloud-provisioned default context/page (same rationale as
        # Browserbase: a fresh context bypasses the provider's fingerprinting).
        self.context = self.browser.contexts[0]
        self.page = self.context.pages[0]
        if self._pin_viewport:
            self._log_viewport_sync()

    def _log_viewport_sync(self) -> None:
        """Audit instrument (read-only): confirm the captured screenshot equals the
        CSS click space — the invariant molmo's coordinate mapping relies on.

        page.mouse.click takes CSS px and projection._coord_to_px de-normalizes by
        the screenshot dims, so clicks are correct iff screenshot dims == innerWidth/
        innerHeight. NOTE: browser-use Cloud may report devicePixelRatio > 1, but the
        CDP Page.captureScreenshot used by _take_screenshot captures at CSS resolution,
        so DPR>1 is harmless as long as the screenshot-vs-CSS check below holds."""
        try:
            dims = self.page.evaluate(
                "() => ({w: window.innerWidth, h: window.innerHeight, dpr: window.devicePixelRatio || 1})"
            )
            ss = _take_screenshot(self.page)
            ss_w, ss_h = int(ss.shape[1]), int(ss.shape[0])
        except Exception as e:  # pragma: no cover - best-effort logging only
            logger.warning("browseruse viewport read-back failed: %s", e)
            return
        w, h, dpr = dims.get("w"), dims.get("h"), dims.get("dpr")
        logger.info(
            "browseruse viewport pinned: requested %dx%d (+%d chrome) -> innerWidth=%s innerHeight=%s dpr=%s, screenshot=%dx%d",
            self.viewport_width, self.viewport_height, _BROWSERUSE_CHROME_HEIGHT_PX, w, h, dpr, ss_w, ss_h,
        )
        if (ss_w, ss_h) != (w, h):
            logger.warning(
                "browseruse screenshot %dx%d != CSS viewport %sx%s (dpr=%s) -> clicks may be misaligned",
                ss_w, ss_h, w, h, dpr,
            )
        if w != self.viewport_width:
            logger.warning("browseruse innerWidth=%s != requested viewport_width %s", w, self.viewport_width)

    def _get_info(self) -> dict[str, Any]:
        return {"browseruse_session_id": self.session_id}

    def close(self):
        # Release the cloud session so we don't leak (billed + counts against the
        # account's max-concurrent-session limit -> HTTP 429). Stop via REST (the
        # SDK's browsers.stop() proved unreliable). No-op on the direct-cdp_url
        # path (no api_key/session we own).
        if self.api_key and self.session_id:
            stop_browseruse_session_rest(self.api_key, self.session_id)
        # Deregister from the process-exit leak guard (already stopped above).
        _unregister_browseruse_session(id(self))
        super().close()
        self.session_id = None


class SimpleEnv(BrowserEnv):
    """Browser environment using a local Chromium instance."""

    # Chromium flags that strip the most obvious automation signals.
    # `--disable-blink-features=AutomationControlled` hides the CDP-driven
    # automation banner Cloudflare/Akamai look for first. The rest are noise
    # reduction so the launch doesn't leak the "fresh profile" first-run
    # checks (extension install prompts, etc) that bots are also flagged on.
    STEALTH_ARGS = [
        "--disable-blink-features=AutomationControlled",
        "--no-default-browser-check",
        "--no-first-run",
        "--disable-extensions",
        "--disable-dev-shm-usage",
        "--disable-features=IsolateOrigins,site-per-process",
    ]

    # User-Agent (matches a real recent Chrome on linux). Playwright's default
    # bundled chromium sends "HeadlessChrome" which anti-bot stacks pattern-match
    # in <50ms. Override at context-level via new_context(user_agent=...).
    DEFAULT_USER_AGENT = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        headless: bool = True,
        channel: str | None = None,
        proxy_server: str | None = None,
        proxy_username: str | None = None,
        proxy_password: str | None = None,
    ):
        super().__init__(start_url, goal, viewport_width, viewport_height, extract_axtree)
        self.headless = headless
        self.channel = channel
        self.proxy_server = proxy_server
        self.proxy_username = proxy_username
        self.proxy_password = proxy_password

    def _launch(self):
        self.playwright = _start_playwright()
        launch_opts: dict = {
            "headless": self.headless,
            "args": self.STEALTH_ARGS,
        }
        if self.channel:
            launch_opts["channel"] = self.channel
        if self.proxy_server:
            proxy_opts: dict = {"server": self.proxy_server}
            if self.proxy_username:
                proxy_opts["username"] = self.proxy_username
            if self.proxy_password:
                proxy_opts["password"] = self.proxy_password
            launch_opts["proxy"] = proxy_opts
        self.browser = self.playwright.chromium.launch(**launch_opts)
        self.context = self.browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            user_agent=self.DEFAULT_USER_AGENT,
            locale="en-US",
            timezone_id="America/Los_Angeles",
        )

        # Apply playwright-stealth fingerprint patches at the context level so
        # they cover every page (current + any popup/new tab opened later).
        # Gate behind MOLMOWEB_DISABLE_STEALTH=1 so we can A/B compare with a
        # plain context without rebuilding the image.
        if os.environ.get("MOLMOWEB_DISABLE_STEALTH", "").lower() not in ("1", "true", "yes"):
            try:
                from playwright_stealth import Stealth  # type: ignore[import-not-found]
                Stealth().apply_stealth_sync(self.context)
            except Exception as e:
                # Stealth is opportunistic — if the lib isn't installed in this
                # image (older build) we keep going with just the chromium args.
                logger.warning("playwright-stealth not applied: %s", e)

        self.page = self.context.new_page()

    def _get_info(self) -> dict[str, Any]:
        return {}