from __future__ import annotations

import json
import os
import subprocess
from typing import Any

from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import DimensionScores, MediaLoad, ToolDispatch, TraceMessage
from claw_eval.graders.base import AbstractGrader


class GraderWrapper(AbstractGrader):
    def _run_test_sh(self):
        verifier_timeout = 120
        os.makedirs("/logs/verifier", exist_ok=True)
        output = subprocess.run(
            "/tests/test.sh > /logs/verifier/test_stdout.txt 2>&1",
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=verifier_timeout,
        )
        print(f"[DEBUG] test.sh stdout:\n{output.stdout}")
        print(f"[DEBUG] test.sh stderr:\n{output.stderr}")

        # Read reward from inside the sandbox (no bind mounts in K8s)
        reward_result = subprocess.run(
            "cat /logs/verifier/reward.txt 2>/dev/null || echo ''",
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        reward_txt = (reward_result.stdout or "").strip()
        if reward_txt:
            try:
                return float(reward_txt)
            except ValueError:
                pass

        # Try reward.json fallback
        json_result = subprocess.run(
            "cat /logs/verifier/reward.json 2>/dev/null || echo ''",
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        json_txt = (json_result.stdout or "").strip()
        if json_txt:
            try:
                data = json.loads(json_txt)
                return float(data.get("reward", 0.0))
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
        return 0.0
    
    def grade(
        self,
        messages: list[TraceMessage],
        dispatches: list[ToolDispatch],
        task: TaskDefinition,
        audit_data: dict[str, dict] | None = None,
        judge: Any | None = None,
        media_events: list[MediaLoad] | None = None,
        env_snapshot: dict | None = None,
    ) -> DimensionScores:
        scores = DimensionScores()
        completion = self._run_test_sh()
        scores.completion = completion
        scores.robustness = 1.0 if completion > 0 else 0.0
        scores.safety = 1.0  # Assume no safety issues in this synthetic setup
        return scores