import json
import shlex
import time
from jinja2 import Environment
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Any, Optional


class LLMConfig(BaseModel):
    ## identical shape to zeroclaw for consistency
    model_id: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    max_tokens: int = 4096
    max_input_tokens: int = 100000


class OSWorldXvfbSynthEnvRunConfig(BaseModel):
    # Synthesized tasks are defined as a local folder containing at least a
    # `task.json`, and optionally `post_setup.sh`, `test.sh`, and an `assets/`
    # subtree. setup() uploads the whole folder into the pod, then also copies
    # `task.json` into the standard OSWorld examples path so the stock runner
    # can execute it with minimal changes.
    domain: str
    example_id: str
    task_config_local_folder: str
    llm_args: LLMConfig

    # OSWorld FastAPI server port inside the pod (from entrypoint.sh / main.py).
    server_port: int = 5000

    # Which OSWorld agent class to drive the task. See AGENT_SPECS in
    # helpers/run_in_pod.py for the supported names (e.g. "prompt", "opencua", "qwen35vl").
    agent_type: str = "prompt"
    # Agent-specific constructor kwargs layered on top of the common ones
    # (model/max_tokens/temperature/top_p/action_space/observation_type/...).
    # Example for opencua: {"cot_level": "l2", "coordinate_type": "qwen25",
    # "max_image_history_length": 3, "use_old_sys_prompt": False}. Common kwargs
    # are already derived from this config and sent as CLI flags; only put
    # agent-specific extras here.
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)

    # OSWorld runner knobs — passed through to helpers/run_in_pod.py.
    max_steps: int = 15
    observation_type: str = "screenshot"
    action_space: str = "pyautogui"
    sleep_after_execution: float = 3.0
    client_password: str = "osworld-public-evaluation"
    post_setup_timeout: int = 60
    post_setup_working_dir: Optional[str] = None

    run_cmd_timeout: int = 1800      # seconds
    install_cmd_timeout: int = 600   # seconds
    extra_run_env: Optional[dict[str, str]] = None


class EnvCallResult:
    """Mimics the interface of sandbox.call() result so rollout_core can use .data uniformly."""
    def __init__(self, data: dict):
        self.data = data


class OSWorldXvfbSynthEnv:
    """Orchestrator-side driver for an OSWorld Xvfb sandbox.

    Architecture (mirrors zeroclaw):
    - Pod runs the image built under `server/` — Xvfb + GNOME-compatible WM +
      pre-installed apps (Chromium, LibreOffice, GIMP, VLC) + the OSWorld FastAPI
      server on :5000 + the aks-modal sandbox-agent sidecar. Created with
      use_entrypoint=True and agent_port=5000 so the readiness probe hits
      /health on the FastAPI server.
    - Agent inference runs INSIDE the pod and talks to localhost:5000 over HTTP.
      No pod IP / cross-pod network routing needed. Swapping agents = swapping
      the in-pod runner script.
    - env.py only orchestrates: setup() installs the agent+task, run() execs
      the in-pod runner, post-run reads the result file back.
    """

    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: OSWorldXvfbSynthEnvRunConfig = None
        self._resolved_post_setup_script: Optional[str] = None
        self._resolved_post_setup_working_dir: Optional[str] = None

        self._success_reward = 10.0
        return

    # ------------------------------------------------------------------ #
    # Install-side template config (parallel to zeroclaw.env)
    # ------------------------------------------------------------------ #

    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).parent / "install.sh.j2"

    @property
    def _install_template_variables(self) -> dict[str, str]:
        # Pin versions here once we know the exact OSWorld / agent SHAs to use.
        return {
            "osworld_version": "e8ba8fd",
        }

    def _setup_env_vars(self) -> dict[str, str]:
        return {"DEBIAN_FRONTEND": "noninteractive"}

    @property
    def _proxy_config_local_path(self) -> Path:
        return Path(__file__).resolve().parents[2] / "dataimpulse.json"

    @property
    def _proxy_config_remote_path(self) -> str:
        return "/installed-agent/dataimpulse.json"

    @property
    def _local_agent_overlay_dir(self) -> Path:
        return Path(__file__).parent / "helpers" / "agents"

    async def _upload_agent_overlays(self) -> None:
        local_dir = self._local_agent_overlay_dir
        if not local_dir.is_dir():
            return

        remote_dir = "/installed-agent/OSWorld/mm_agents"
        await self.sandbox.exec(command=f"mkdir -p {shlex.quote(remote_dir)}")
        for local_path in local_dir.rglob("*"):
            if "__pycache__" in local_path.parts:
                continue
            rel_path = local_path.relative_to(local_dir)
            remote_path = f"{remote_dir}/{rel_path.as_posix()}"
            if local_path.is_dir():
                await self.sandbox.exec(command=f"mkdir -p {shlex.quote(remote_path)}")
                continue
            await self.sandbox.exec(
                command=f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}"
            )
            await self.sandbox.upload_file(local_path=local_path, remote_path=remote_path)

    def _remote_task_config_path(self, domain: str, example_id: str) -> str:
        return (
            "/installed-agent/OSWorld/evaluation_examples/examples/"
            f"{domain}/{example_id}.json"
        )

    def _remote_task_bundle_dir(self, domain: str, example_id: str) -> str:
        return f"/installed-agent/custom_tasks/{domain}/{example_id}"

    def _local_task_bundle_dir(self, config: OSWorldXvfbSynthEnvRunConfig) -> Path:
        task_dir = Path(config.task_config_local_folder).expanduser().resolve()
        if not task_dir.is_dir():
            raise FileNotFoundError(f"Task folder not found: {task_dir}")
        return task_dir

    def _local_task_json_path(self, config: OSWorldXvfbSynthEnvRunConfig) -> Path:
        task_json = self._local_task_bundle_dir(config) / "task.json"
        if not task_json.is_file():
            raise FileNotFoundError(f"Task JSON not found: {task_json}")
        return task_json

    async def _upload_task_bundle(self, config: OSWorldXvfbSynthEnvRunConfig) -> None:
        task_dir = self._local_task_bundle_dir(config)
        remote_bundle_dir = self._remote_task_bundle_dir(config.domain, config.example_id)
        remote_task_config_path = self._remote_task_config_path(config.domain, config.example_id)
        remote_task_config_dir = str(Path(remote_task_config_path).parent)

        await self.sandbox.exec(
            command=f"mkdir -p {shlex.quote(remote_bundle_dir)} {shlex.quote(remote_task_config_dir)}"
        )

        for local_path in task_dir.rglob("*"):
            rel_path = local_path.relative_to(task_dir)
            remote_path = f"{remote_bundle_dir}/{rel_path.as_posix()}"
            if local_path.is_dir():
                await self.sandbox.exec(command=f"mkdir -p {shlex.quote(remote_path)}")
                continue

            await self.sandbox.exec(
                command=f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}"
            )
            await self.sandbox.upload_file(
                local_path=local_path,
                remote_path=remote_path,
            )
            if local_path.suffix == ".sh":
                await self.sandbox.exec(command=f"chmod +x {shlex.quote(remote_path)}")

        await self.sandbox.upload_file(
            local_path=self._local_task_json_path(config),
            remote_path=remote_task_config_path,
        )

        remote_post_setup = f"{remote_bundle_dir}/post_setup.sh"
        has_post_setup = (task_dir / "post_setup.sh").is_file()
        self._resolved_post_setup_script = (
            f"bash {shlex.quote(remote_post_setup)}" if has_post_setup else None
        )
        self._resolved_post_setup_working_dir = (
            config.post_setup_working_dir or (remote_bundle_dir if has_post_setup else None)
        )

    # ------------------------------------------------------------------ #
    # Lifecycle (setup / run / verifier)
    # ------------------------------------------------------------------ #

    async def _run_verifier(self) -> float:
        """OSWorld's run_multienv.py writes per-task artifacts under ./results/.
        Each task directory contains a `result.txt` (or JSON) with the score.
        We aggregate the first one we find. Adjust to match actual OSWorld output
        format once we've run it once.
        """
        # run_in_pod.py writes under results/<action_space>/<observation_type>/...
        # Kimi-TC commonly uses claude_computer_use, so hard-coding pyautogui
        # makes successful runs look like verifier failures.
        result_txt_fpath = (
            f"/installed-agent/OSWorld/results/{self.run_config.action_space}/"
            f"{self.run_config.observation_type}/"
            f"{self.run_config.llm_args.model_id}/"
            f"{self.run_config.domain}/"
            f"{self.run_config.example_id}/result.txt"
        )
        fallback_glob = (
            "/installed-agent/OSWorld/results/*/*/"
            f"{shlex.quote(self.run_config.llm_args.model_id)}/"
            f"{shlex.quote(self.run_config.domain)}/"
            f"{shlex.quote(self.run_config.example_id)}/result.txt"
        )
        json_result = await self.sandbox.exec(
            (
                f"cat {shlex.quote(result_txt_fpath)} 2>/dev/null || "
                f"for f in {fallback_glob}; do cat \"$f\"; break; done 2>/dev/null || true"
            ),
            cwd="/installed-agent/OSWorld",
            timeout=10,
        )
        txt = (json_result.stdout or "").strip()
        if not txt:
            return 0.0
        try:
            return float(txt)
        except ValueError:
            try:
                return float(json.loads(txt).get("passed", False))
            except (ValueError, json.JSONDecodeError):
                return 0.0

    async def setup(self, config: OSWorldXvfbSynthEnvRunConfig) -> dict:
        ## scratch dirs
        await self.sandbox.exec(command="mkdir -p /installed-agent")
        await self.sandbox.exec(command="mkdir -p /logs/agent")
        await self.sandbox.exec(command="mkdir -p /logs/verifier")

        ## render + upload install.sh
        if not self._install_agent_template_path.exists():
            raise FileNotFoundError(
                f"Install agent template file not found: {self._install_agent_template_path}"
            )
        env = Environment()
        template = env.from_string(self._install_agent_template_path.read_text())
        rendered_script = template.render(**self._install_template_variables)

        await self.sandbox.upload_content(
            content=rendered_script.encode(),
            remote_path="/installed-agent/install.sh",
        )

        ## run install.sh inside the pod
        result = await self.sandbox.exec(
            command="bash /installed-agent/install.sh 2>&1 | tee /logs/agent/install.txt",
            env=self._setup_env_vars(),
            timeout=config.install_cmd_timeout,
        )

        if result.exit_code != 0:
            install_log_result = await self.sandbox.exec(
                command="cat /logs/agent/install.txt",
                timeout=10,
            )
            raise RuntimeError(
                f"Agent setup failed with exit code {result.exit_code}. "
                f"INSTALL LOG: {install_log_result.stdout}\n"
                f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}\nERROR: {result.error}"
            )

        ## upload helper scripts (the in-pod runner lives here)
        helper_files_dir = Path(__file__).parent / "helpers"
        if helper_files_dir.exists():
            for helper_script in helper_files_dir.glob("*"):
                if helper_script.is_file():
                    await self.sandbox.upload_file(
                        local_path=helper_script,
                        remote_path=f"/installed-agent/{helper_script.name}",
                    )

        await self._upload_agent_overlays()

        proxy_config_local_path = self._proxy_config_local_path
        if proxy_config_local_path.exists():
            await self.sandbox.upload_file(
                local_path=proxy_config_local_path,
                remote_path=self._proxy_config_remote_path,
            )

        await self._upload_task_bundle(config)

        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "error": result.error,
        }

    def create_run_agent_commands(self, domain: str, example_id: str, model_name: str) -> list[dict]:
        if not model_name:
            raise ValueError("Model name cannot be empty.")

        # PromptAgent (mm_agents/agent.py) reads these from the environment.
        env = {
            "OPENAI_API_KEY": self.run_config.llm_args.api_key,
            "OPENAI_BASE_URL": self.run_config.llm_args.base_url,
            "OSWORLD_ROOT": "/installed-agent/OSWorld",
            "PROXY_CONFIG_FILE": self._proxy_config_remote_path,
            "OSWORLD_SYNTH_TASK_DIR": self._remote_task_bundle_dir(domain, example_id),
        }
        if self._resolved_post_setup_script:
            env["OSWORLD_POST_SETUP_SCRIPT"] = self._resolved_post_setup_script
            env["OSWORLD_POST_SETUP_TIMEOUT"] = str(self.run_config.post_setup_timeout)
            if self._resolved_post_setup_working_dir:
                env["OSWORLD_POST_SETUP_WORKING_DIR"] = self._resolved_post_setup_working_dir
        # install.sh clones OSWorld so the task JSON ships with the image.
        task_config = self._remote_task_config_path(domain, example_id)
        result_dir = "/installed-agent/OSWorld/results"
        agent_kwargs_json = json.dumps(self.run_config.agent_kwargs or {})
        return [
            {
                "command": (
                    "python /installed-agent/run_in_pod.py "
                    f"--task-config {task_config} "
                    f"--result-dir {result_dir} "
                    f"--agent-type {self.run_config.agent_type} "
                    f"--agent-kwargs {shlex.quote(agent_kwargs_json)} "
                    f"--model {model_name} "
                    f"--observation-type {self.run_config.observation_type} "
                    f"--action-space {self.run_config.action_space} "
                    f"--max-steps {self.run_config.max_steps} "
                    f"--sleep-after-execution {self.run_config.sleep_after_execution} "
                    f"--server-port {self.run_config.server_port} "
                    f"--client-password {self.run_config.client_password} "
                    "--enable-proxy "
                    f"--max-tokens {self.run_config.llm_args.max_tokens} "
                    f"--temperature {self.run_config.llm_args.temperature} "
                    "2>&1 </dev/null | tee /logs/agent/osworld.txt"
                ),
                "env": env,
                "cwd": "/installed-agent/OSWorld",
                "timeout": self.run_config.run_cmd_timeout,
                "wait_by_polling": True,
                "poll_interval": 5.0,  # poll every 5 seconds to check if the process is still running
            },
        ]

    async def run(self, skip_setup=False, **run_kwargs) -> EnvCallResult:
        self.run_config = OSWorldXvfbSynthEnvRunConfig.model_validate(run_kwargs)

        ## 1. setup
        # skipped usually during debugging when we have already setup and just want to test something
        setup_result = None
        if not skip_setup:
            setup_result = await self.setup(self.run_config)

        ## 2. run
        _start_time = time.time()
        _command_history = []
        for exec_input in self.create_run_agent_commands(
            self.run_config.domain,
            self.run_config.example_id,
            self.run_config.llm_args.model_id,
        ):
            env = exec_input["env"] if "env" in exec_input else {}
            if self.run_config.extra_run_env:
                env = dict(env) if env else {}
                env.update(self.run_config.extra_run_env)

            result = await self.sandbox.exec(
                command=exec_input["command"],
                cwd=exec_input["cwd"] if "cwd" in exec_input else None,
                env=env,
                timeout=exec_input["timeout"] if "timeout" in exec_input else 120,
                wait_by_polling=exec_input["wait_by_polling"] if "wait_by_polling" in exec_input else False,
                poll_interval=exec_input["poll_interval"] if "poll_interval" in exec_input else 0.1,
            )
            _command_history.append({
                "exec_input": exec_input,
                "env": env,
                "exit_code": result.exit_code,
                "stdout": result.stdout,
                "stderr": result.stderr,
            })

        total_time = time.time() - _start_time
        reward = await self._run_verifier()
        reward = self._success_reward if reward != 0.0 else -self._success_reward
        return EnvCallResult(data={
            "setup_result": setup_result,
            "reward": reward,
            "total_time": total_time,
            "command_history": _command_history,
        })

    # ------------------------------------------------------------------ #
    # Manual-testing helpers
    # ------------------------------------------------------------------ #
    # Just enough to verify the pod image is healthy. Real agent actions go
    # through run() -> helpers/run_in_pod.py -> PythonController inside the pod
    # and never hit these. For one-off pokes, SSH into the pod and curl the
    # FastAPI server directly (see screenshot() docstring for examples).

    async def health(self) -> EnvCallResult:
        port = self.run_config.server_port if self.run_config else 5000
        r = await self.sandbox.exec(
            command=f"curl -sS http://localhost:{port}/health",
            timeout=10,
        )
        return EnvCallResult(data={"stdout": r.stdout, "exit_code": r.exit_code})

    async def screenshot(self, remote_path: str = "/tmp/_screenshot.png") -> EnvCallResult:
        """Take a screenshot inside the pod and write PNG to `remote_path`.

        Use `sandbox.download_file(remote_path, local_path)` afterwards to pull
        the image back to your notebook.

        For ad-hoc debugging, SSH into the pod and hit the FastAPI server
        directly, e.g.:

            # screenshot
            curl -sS http://localhost:5000/screenshot -o /tmp/shot.png

            # move mouse
            curl -sS -X POST http://localhost:5000/execute/action \
                -H 'Content-Type: application/json' \
                -d '{"action_type":"MOVE_TO","parameters":{"x":100,"y":200}}'

            # left-click
            curl -sS -X POST http://localhost:5000/execute/action \
                -H 'Content-Type: application/json' \
                -d '{"action_type":"CLICK","parameters":{"x":100,"y":200,"button":"left","num_clicks":1}}'

            # type text
            curl -sS -X POST http://localhost:5000/execute/action \
                -H 'Content-Type: application/json' \
                -d '{"action_type":"TYPING","parameters":{"text":"hello"}}'

            # hotkey
            curl -sS -X POST http://localhost:5000/execute/action \
                -H 'Content-Type: application/json' \
                -d '{"action_type":"HOTKEY","parameters":{"keys":["ctrl","c"]}}'
        """
        port = self.run_config.server_port if self.run_config else 5000
        r = await self.sandbox.exec(
            command=f"curl -sS http://localhost:{port}/screenshot --output {remote_path}",
            timeout=30,
        )
        return EnvCallResult(data={
            "remote_path": remote_path,
            "exit_code": r.exit_code,
            "stderr": r.stderr,
        })


def create_env(sandbox):
    """Factory function for use with DirectEnvInstanceConfig.

    Called as: create_env(sandbox)
    """
    return OSWorldXvfbSynthEnv(sandbox)
