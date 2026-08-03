"""Shared in-pod DesktopEnv variant used by run_in_pod.py.

Kept in its own file so the no-op recording / no-op provider patches live in
exactly one place; run_in_pod.py (and any future custom runner) imports from
here.
"""
from __future__ import annotations

import logging
import os
import sys

# Make the in-pod OSWorld clone importable.
OSWORLD_ROOT = os.environ.get("OSWORLD_ROOT", "/installed-agent/OSWorld")
if OSWORLD_ROOT not in sys.path:
    sys.path.insert(0, OSWORLD_ROOT)

from desktop_env.controllers.python import PythonController  # noqa: E402
from desktop_env.controllers.setup import SetupController  # noqa: E402
from desktop_env.desktop_env import DesktopEnv  # noqa: E402


logger = logging.getLogger("desktopenv.experiment")


class InPodDesktopEnv(DesktopEnv):
    """DesktopEnv variant that assumes the FastAPI server is already running on
    localhost inside the current container. No provider, no snapshot revert,
    no pod lifecycle — aks-modal owns all of that.
    """

    def __init__(
        self,
        server_port: int = 5000,
        chromium_port: int = 9222,
        vnc_port: int = 8006,
        vlc_port: int = 8080,
        action_space: str = "pyautogui",
        cache_dir: str = "cache",
        screen_size: tuple[int, int] = (1920, 1080),
        require_a11y_tree: bool = False,
        require_terminal: bool = False,
        os_type: str = "Ubuntu",
        client_password: str = "osworld-public-evaluation",
        enable_proxy: bool = False,
    ):
        # Bypass DesktopEnv.__init__ entirely — it would try to spin up a
        # provider-managed VM. We just set the attributes run_single_example
        # and the controllers actually read.
        self.provider_name = "in-pod"
        self.region = None
        self.enable_proxy = enable_proxy
        self.current_use_proxy = False
        self.manager = None
        self.provider = None
        self.os_type = os_type
        self.path_to_vm = "in-pod"
        self.snapshot_name = "in-pod"
        self.cache_dir_base = cache_dir
        self.headless = True
        self.require_a11y_tree = require_a11y_tree
        self.require_terminal = require_terminal
        self.client_password = client_password

        self.screen_width, self.screen_height = screen_size
        self.server_port = server_port
        self.chromium_port = chromium_port
        self.vnc_port = vnc_port
        self.vlc_port = vlc_port

        # Fresh pod == clean state; no revert needed unless/until the
        # orchestrator decides to reuse pods across tasks.
        self.is_environment_used = False

        self.vm_ip = "127.0.0.1"
        self.controller = PythonController(vm_ip=self.vm_ip, server_port=self.server_port)
        # Recording endpoints on the in-pod FastAPI server are flaky (500/400)
        # and we don't need the video, so no-op them to skip the HTTP retries.
        self.controller.start_recording = lambda: None
        self.controller.end_recording = lambda *a, **kw: None
        self.setup_controller = SetupController(
            vm_ip=self.vm_ip,
            server_port=self.server_port,
            chromium_port=self.chromium_port,
            vlc_port=self.vlc_port,
            cache_dir=self.cache_dir_base,
            client_password=self.client_password,
            screen_width=self.screen_width,
            screen_height=self.screen_height,
        )

        assert action_space in ["computer_13", "pyautogui", "claude_computer_use", "autoglm_computer_use"]
        self.action_space = action_space

        self.instruction = None
        self._traj_no = -1
        self._step_no = 0
        self.action_history = []

    def _start_emulator(self):
        # Pod is already up; controllers already point at localhost.
        return

    def _revert_to_snapshot(self):
        # No snapshot mechanism in-pod. The orchestrator is expected to create
        # a new pod per task for now. If we ever reuse pods, implement a soft
        # reset via the FastAPI server here.
        logger.warning(
            "InPodDesktopEnv._revert_to_snapshot called but pod reuse is not "
            "supported; proceeding without a revert."
        )

    def _save_state(self, snapshot_name=None):
        return

    def evaluate(self):
        if (
            isinstance(getattr(self, "evaluator", None), dict)
            and self.evaluator.get("allow_fail_verifier")
            and self.action_history
        ):
            last_action = self.action_history[-1]
            is_fail = (
                last_action == "FAIL"
                or (
                    isinstance(last_action, dict)
                    and last_action.get("action_type") == "FAIL"
                )
            )
            if is_fail:
                self.action_history[-1] = "DONE"
                try:
                    return super().evaluate()
                finally:
                    self.action_history[-1] = last_action
        return super().evaluate()

    def close(self):
        return
