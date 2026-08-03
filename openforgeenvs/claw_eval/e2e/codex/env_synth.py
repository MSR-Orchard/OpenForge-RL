"""
Used for running synthesized CLAW tasks with Codex CLI.

The task image is expected to contain the task runtime files and Codex
installation. The host-side task_dir provides task.yaml and tests/.
"""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


DEFAULT_CODEX_HOME = "/root/.codex"
DEFAULT_WORKSPACE_DIR = "/app"
SOURCE_NVM = 'if [ -s "$HOME/.nvm/nvm.sh" ]; then . "$HOME/.nvm/nvm.sh"; fi'



class LLMConfig(BaseModel):
    # The following three fields need to match ProxiedLLMConfig.
    model_id: str
    base_url: str
    api_key: str
    # These are carried for config compatibility with other harnesses.
    temperature: float
    max_tokens: int
    max_input_tokens: int


class CodexSynthRunConfig(BaseModel):
    task_dir: str
    llm_args: LLMConfig
    serper_api_url: str = "https://google.serper.dev/search"
    serper_api_key: str = ""
    brave_api_key: str = ""

    run_cmd_timeout: int = 1800
    install_cmd_timeout: int = 300
    extra_run_env: dict[str, str] | None = None

    codex_home: str = DEFAULT_CODEX_HOME
    workspace_dir: str = DEFAULT_WORKSPACE_DIR
    model_provider: str = "vllm"
    wire_api: str = "responses"
    bypass_approvals_and_sandbox: bool = True
    reasoning_effort: str | None = None
    codex_disable_features: list[str] = Field(default_factory=lambda: ["multi_agent"])
    codex_extra_args: list[str] = Field(default_factory=list)


class EnvCallResult:
    """Mimics sandbox.call() results so rollout_core can use .data uniformly."""

    def __init__(self, data: dict):
        self.data = data


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _toml_table_key(value: str) -> str:
    if value.replace("_", "").replace("-", "").isalnum():
        return value
    return _toml_string(value)


class CodexSynthEnv:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: CodexSynthRunConfig | None = None
        self._task_config = None

        self._success_reward = 10.0
        self._step_penalty = -0.1

    async def _run_verifier(self) -> float:
        """Upload tests/ to sandbox, run test.sh, and read reward."""
        assert self._task_config is not None, (
            "Task config not loaded. Did you forget to call setup()?"
        )

        await self.sandbox.exec("mkdir -p /logs/verifier /tests", timeout=10)

        if self.tests_dir.exists():
            for file_path in self.tests_dir.rglob("*"):
                if file_path.is_file():
                    rel_path = file_path.relative_to(self.tests_dir)
                    await self.sandbox.upload_content(
                        content=file_path.read_bytes(),
                        remote_path=f"/tests/{rel_path}",
                    )

        await self.sandbox.exec("chmod +x /tests/test.sh", timeout=10)

        verifier_timeout = int(
            self._task_config.get("verifier", {}).get(
                "timeout_sec",
                self._task_config.get("verifier_timeout_sec", 120),
            )
        )
        await self.sandbox.exec(
            "/tests/test.sh > /logs/verifier/test_stdout.txt 2>&1",
            timeout=verifier_timeout,
        )

        reward_result = await self.sandbox.exec(
            "cat /logs/verifier/reward.txt 2>/dev/null || echo ''",
            timeout=10,
        )
        reward_txt = (reward_result.stdout or "").strip()
        if reward_txt:
            try:
                return float(reward_txt)
            except ValueError:
                pass

        json_result = await self.sandbox.exec(
            "cat /logs/verifier/reward.json 2>/dev/null || echo ''",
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

    async def _cleanup_verifier(self):
        """Remove test files and verifier logs so the agent cannot inspect them."""
        await self.sandbox.exec("rm -rf /tests/* /logs/verifier/*", timeout=10)

    def _load_task_env_vars(self) -> dict[str, str]:
        assert self.run_config is not None, "Run config not loaded."

        env = {
            "SERP_API_URL": self.run_config.serper_api_url,
            "SERP_DEV_KEY": self.run_config.serper_api_key,
            "SERPER_API_KEY": self.run_config.serper_api_key,
            "BRAVE_API_KEY": self.run_config.brave_api_key,
        }
        env_vars_path = self.task_dir / "environment" / "env_vars.json"
        if env_vars_path.exists():
            env.update(json.loads(env_vars_path.read_text()))
            print("[setup] Loaded env vars from env_vars.json")
        return {key: str(value) for key, value in env.items()}

    def _build_codex_config(self, config: CodexSynthRunConfig) -> str:
        provider_key = _toml_table_key(config.model_provider)
        project_key = _toml_string(config.workspace_dir)
        return "\n".join(
            [
                f"model = {_toml_string(config.llm_args.model_id)}",
                f"model_provider = {_toml_string(config.model_provider)}",
                "",
                f"[model_providers.{provider_key}]",
                f"name = {_toml_string(config.model_provider)}",
                f"base_url = {_toml_string(config.llm_args.base_url)}",
                'env_key = "OPENAI_API_KEY"',
                f"wire_api = {_toml_string(config.wire_api)}",
                "",
                f"[projects.{project_key}]",
                'trust_level = "trusted"',
                "",
            ]
        )

    def _task_prompt(self) -> str:
        prompt_field = self._task_config.get("prompt", "")
        if isinstance(prompt_field, dict):
            return str(prompt_field.get("text", ""))
        return str(prompt_field)

    async def setup(self, config: CodexSynthRunConfig) -> dict:
        self.run_config = config
        self.task_dir = Path(config.task_dir)
        self.tests_dir = self.task_dir / "tests"

        task_yaml_fpath = self.task_dir / "task.yaml"
        if not task_yaml_fpath.exists():
            raise FileNotFoundError(f"Task YAML not found: {task_yaml_fpath}")
        self._task_config = yaml.safe_load(task_yaml_fpath.read_text())

        await self.sandbox.exec(command="mkdir -p /installed-agent/task")
        await self.sandbox.exec(command="mkdir -p /logs/agent")
        await self.sandbox.exec(command=f"mkdir -p {shlex.quote(config.codex_home)}")

        await self.sandbox.upload_file(
            local_path=task_yaml_fpath,
            remote_path="/installed-agent/task/task.yaml",
        )

        await self.sandbox.upload_content(
            content=self._build_codex_config(config).encode(),
            remote_path=f"{config.codex_home}/config.toml",
        )
        await self.sandbox.upload_content(
            content=json.dumps({"OPENAI_API_KEY": config.llm_args.api_key}).encode(),
            remote_path=f"{config.codex_home}/auth.json",
        )

        version_result = await self.sandbox.exec(
            command=f"{SOURCE_NVM}; codex --version",
            env={"CODEX_HOME": config.codex_home},
            timeout=config.install_cmd_timeout,
        )
        if version_result.exit_code != 0:
            raise RuntimeError(
                f"Codex setup failed with exit code {version_result.exit_code}. "
                f"STDOUT: {version_result.stdout}\n"
                f"STDERR: {version_result.stderr}\n"
                f"ERROR: {version_result.error}"
            )

        check = await self.sandbox.exec(
            command="test -f /installed-agent/post_setup.sh && echo EXISTS || echo MISSING",
            timeout=10,
        )
        if "EXISTS" in (check.stdout or ""):
            print("[setup] Running post_setup.sh")
            svc_result = await self.sandbox.exec(
                command="bash /installed-agent/post_setup.sh 2>&1",
                timeout=30,
                env=self._load_task_env_vars(),
            )
            if svc_result.exit_code != 0:
                raise RuntimeError(
                    f"post_setup.sh failed with exit code {svc_result.exit_code}. "
                    f"STDOUT: {svc_result.stdout}\n"
                    f"STDERR: {svc_result.stderr}\n"
                    f"ERROR: {svc_result.error}"
                )
            print("[setup] post_setup.sh completed successfully.")

        return {
            "exit_code": version_result.exit_code,
            "stdout": version_result.stdout,
            "stderr": version_result.stderr,
            "error": version_result.error,
        }

    def create_run_agent_commands(self, model_name: str) -> list[dict]:
        if not model_name:
            raise ValueError("Model name cannot be empty.")

        env = self._load_task_env_vars()
        env.update(
            {
                "CODEX_HOME": self.run_config.codex_home,
                "OPENAI_API_KEY": self.run_config.llm_args.api_key,
            }
        )

        codex_args = ["codex", "exec"]
        for feature in self.run_config.codex_disable_features:
            codex_args.extend(["--disable", feature])
        codex_args.append("--skip-git-repo-check")
        if self.run_config.bypass_approvals_and_sandbox:
            codex_args.append("--dangerously-bypass-approvals-and-sandbox")
        if self.run_config.reasoning_effort:
            codex_args.extend(
                ["-c", f"model_reasoning_effort={self.run_config.reasoning_effort}"]
            )
        codex_args.extend(self.run_config.codex_extra_args)
        codex_args.append("--")
        codex_args.append(self._task_prompt().strip())

        command = (
            f"{SOURCE_NVM}; "
            f"{shlex.join(codex_args)} "
            "2>&1 </dev/null | tee /logs/agent/codex.txt"
        )

        return [
            {
                "command": command,
                "env": env,
                "cwd": self.run_config.workspace_dir,
                "timeout": self.run_config.run_cmd_timeout,
                "wait_by_polling": True,
                "poll_interval": 5.0,
            },
        ]

    async def run(self, **run_kwargs) -> EnvCallResult:
        self.run_config = CodexSynthRunConfig.model_validate(run_kwargs)

        setup_result = await self.setup(self.run_config)

        start_time = time.time()
        command_history = []
        for exec_input in self.create_run_agent_commands(
            self.run_config.llm_args.model_id
        ):
            env = exec_input.get("env", {})
            if self.run_config.extra_run_env:
                env = dict(env)
                env.update(self.run_config.extra_run_env)

            result = await self.sandbox.exec(
                command=exec_input["command"],
                cwd=exec_input.get("cwd"),
                env=env,
                timeout=exec_input.get("timeout", 120),
                wait_by_polling=exec_input.get("wait_by_polling", False),
                poll_interval=exec_input.get("poll_interval", 0.1),
            )
            command_history.append(
                {
                    "exec_input": exec_input,
                    "env": env,
                    "exit_code": result.exit_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            )

        total_time = time.time() - start_time
        reward = await self._run_verifier()
        if reward <= 0.0:
            reward = -self._success_reward
        else:
            reward = self._success_reward

        return EnvCallResult(
            data={
                "setup_result": setup_result,
                "reward": reward,
                "total_time": total_time,
                "command_history": command_history,
            }
        )


def create_env(sandbox):
    """Factory function for use with DirectEnvInstanceConfig.

    Called as: create_env(sandbox)
    All kwargs are forwarded to CodexSynthRunConfig.
    """
    return CodexSynthEnv(sandbox)
