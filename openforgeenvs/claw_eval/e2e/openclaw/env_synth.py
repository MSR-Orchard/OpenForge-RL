"""
Used for running on our SYNTHESZIED tasks, which is a hybrid structure bewteen TB2 and claw-eval
"""
import json
import os
import time
import yaml
import shlex
from jinja2 import Environment
from pathlib import Path
from pydantic import BaseModel


class LLMConfig(BaseModel):
    ## the following three fields needs to be identical to ProxiedLLMConfig
    model_id: str
    base_url: str
    api_key: str
    # the following are technically extra
    temperature: float
    # not used
    max_tokens: int
    max_input_tokens: int


class OpenCLAWSynthRunConfig(BaseModel):
    task_dir: str          # path in main machine (not in sandbox)
    llm_args: LLMConfig
    serper_api_url: str = 'https://google.serper.dev/search'
    serper_api_key: str = ''
    brave_api_key: str = ''

    run_cmd_timeout: int = 1800  # seconds
    install_cmd_timeout: int = 300  # seconds
    extra_run_env: dict[str, str] | None = None


class EnvCallResult:
    """Mimics the interface of sandbox.call() result so rollout_core can use .data uniformly."""
    def __init__(self, data: dict):
        self.data = data


CONTAINER_OPENCLAW_HOME = "/home/node/.openclaw"
CONTAINER_WORKSPACE = "/home/node/workspace"
OPENCLAW_AGENT_NAME = "myagent"

class OpenCLAWSynthEnv:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: OpenCLAWSynthRunConfig = None
        self._task_config = None

        self._success_reward = 10.0
        self._step_penalty = -0.1
        return

    async def _run_verifier(self) -> float:
        """Upload tests/ to sandbox, run test.sh, read reward."""
        assert self._task_config is not None, "Task config not loaded. Did you forget to call setup()?"

        await self.sandbox.exec("mkdir -p /logs/verifier /tests", timeout=10)  # ensure test and log dirs exist for verifier

        # Upload each file in tests/ to /tests/ in the sandbox
        if self.tests_dir.exists():
            for file_path in self.tests_dir.rglob("*"):
                if file_path.is_file():
                    rel_path = file_path.relative_to(self.tests_dir)
                    remote_path = f"/tests/{rel_path}"
                    content = file_path.read_bytes()
                    await self.sandbox.upload_content(content, remote_path)

        # Make test script executable and run it
        await self.sandbox.exec("chmod +x /tests/test.sh", timeout=10)

        verifier_timeout = int(
            self._task_config.get("verifier", {}).get("timeout_sec", 120)
        )
        await self.sandbox.exec(
            "/tests/test.sh > /logs/verifier/test_stdout.txt 2>&1",
            timeout=verifier_timeout,
        )

        # Read reward from inside the sandbox (no bind mounts in K8s)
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

        # Try reward.json fallback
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
        json_result = await self.sandbox.exec(
            "cat /logs/verifier/result.json 2>/dev/null || echo ''",
            timeout=10,
        )
        json_txt = (json_result.stdout or "").strip()
        if json_txt:
            try:
                data = json.loads(json_txt)
                return float(data.get("passed", False))
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
        return 0.0
    
    @property
    def _install_template_variables(self) -> dict[str, str]:
        return {}

    def _setup_env_vars(self) -> dict[str, str]:
        """Environment variables during setup()."""
        return {"DEBIAN_FRONTEND": "noninteractive"}

    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).parent / "install_synth.sh.j2"
    
    async def setup(self, config: OpenCLAWSynthRunConfig) -> dict:
        """we assume the image is built on openclaw:main, so openclaw installation is NOT scripted here

        Args:
            config (OpenCLAWSynthRunConfig): _description_
        """
        ## load instruction and tests
        self.task_dir = Path(config.task_dir)
        self.tests_dir = self.task_dir / "tests"

        task_yaml_fpath = self.task_dir / "task.yaml"
        if not task_yaml_fpath.exists():
            raise FileNotFoundError(f"Task YAML not found: {task_yaml_fpath}")
        self._task_config = yaml.safe_load(task_yaml_fpath.read_text())
        
        ## install agent
        ## TODO: for speed/robustness purposes agent installation SHOULD BE DONE during docker
        ## image built stage. However for tb2 each task image is ALREADY built/specified.
        ## so for simplicity we do it dynamically here
        await self.sandbox.exec(command="mkdir -p /installed-agent")
        await self.sandbox.exec(command="mkdir -p /logs/agent")

        # 1. install basic dependencies using install.sh.j2 template
        if not self._install_agent_template_path.exists():
            raise FileNotFoundError(
                f"Install agent template file not found: {
                    self._install_agent_template_path
                }"
            )
        env = Environment()
        template = env.from_string(self._install_agent_template_path.read_text())
        rendered_script = template.render(**self._install_template_variables)

        await self.sandbox.upload_content(
            content=rendered_script.encode(),
            remote_path="/installed-agent/install.sh",
        )

        result = await self.sandbox.exec(
            command="bash /installed-agent/install.sh 2>&1 | tee /logs/agent/install.txt",
            env=self._setup_env_vars(),
            timeout=config.install_cmd_timeout,
        )

        if result.exit_code != 0:
            # read from install.txt for more details
            install_log_result = await self.sandbox.exec(
                command="cat /logs/agent/install.txt",
                timeout=10,
            )
            raise RuntimeError(
                f"Agent setup failed with exit code {result.exit_code}. "
                f"INSTALL LOG: {install_log_result.stdout}\n"
                f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}\nERROR: {result.error}"
            )

        # 2. copy over openclaw related settings
        openclaw_model_config_tmpl_path = Path(__file__).parent / "openclaw.json.j2"
        if not openclaw_model_config_tmpl_path.exists():
            raise FileNotFoundError(f"OpenCLAW model config template not found: {openclaw_model_config_tmpl_path}")
        openclaw_model_config_template = env.from_string(openclaw_model_config_tmpl_path.read_text())
        openclaw_model_config = openclaw_model_config_template.render(
            llm_model_id=config.llm_args.model_id,
            llm_base_url=config.llm_args.base_url,
        )
        await self.sandbox.upload_content(
            content=openclaw_model_config.encode(),
            remote_path=os.path.join(CONTAINER_OPENCLAW_HOME, "openclaw.json"),
        )
        openclaw_dotenv_tmpl_path = Path(__file__).parent / ".env.j2"
        if not openclaw_dotenv_tmpl_path.exists():
            raise FileNotFoundError(f"OpenCLAW .env template not found: {openclaw_dotenv_tmpl_path}")
        openclaw_dotenv_template = env.from_string(openclaw_dotenv_tmpl_path.read_text())
        openclaw_dotenv = openclaw_dotenv_template.render(
            llm_api_key=config.llm_args.api_key,
            brave_api_key=config.brave_api_key,
        )
        await self.sandbox.upload_content(
            content=openclaw_dotenv.encode(),
            remote_path=os.path.join(CONTAINER_OPENCLAW_HOME, ".env"),
        )

        # 3. upload task yaml file
        await self.sandbox.exec(command="mkdir -p /installed-agent/task")
        await self.sandbox.upload_file(
            local_path=task_yaml_fpath,
            remote_path=f"/installed-agent/task/task.yaml",
        )

        ## 4. run post_setup.sh if it exists (e.g. start mock services, activate faketime)
        # Must be at /installed-agent/post_setup.sh and be executable.
        # Defined in the task's Dockerfile via COPY + chmod.
        check = await self.sandbox.exec(
            command="test -f /installed-agent/post_setup.sh && echo EXISTS || echo MISSING",
            timeout=10,
        )
        if "EXISTS" in (check.stdout or ""):
            print("[setup] Running post_setup.sh")
            svc_result = await self.sandbox.exec(
                command="bash /installed-agent/post_setup.sh 2>&1",
                timeout=30,
                env={
                    "SERP_API_URL": self.run_config.serper_api_url,
                    "SERP_DEV_KEY": self.run_config.serper_api_key,
                    "SERPER_API_KEY": self.run_config.serper_api_key,
                }
            )
            if svc_result.exit_code != 0:
                raise RuntimeError(
                    f"post_setup.sh failed with exit code {svc_result.exit_code}. "
                    f"STDOUT: {svc_result.stdout}\nSTDERR: {svc_result.stderr}\nERROR: {svc_result.error}"
                )
            else:
                print("[setup] post_setup.sh completed successfully.")
        
        ## 5. run openclaw agents add somerandomagent --model vllm/q30ba3b-grpo-0410npspugall-ckpt144 --workspace ~/.openclaw/workspace --non-interactive
        openclaw_agent_add_cmd = (
            f"openclaw agents add {OPENCLAW_AGENT_NAME} "
            f"--model vllm/{config.llm_args.model_id} "
            f"--workspace {CONTAINER_WORKSPACE} "
            f"--non-interactive "
        )
        add_result = await self.sandbox.exec(
            command=openclaw_agent_add_cmd,
            timeout=120,
        )
        if add_result.exit_code != 0:
            raise RuntimeError(
                f"Failed to add OpenCLAW agent with exit code {add_result.exit_code}. "
                f"CMD: {openclaw_agent_add_cmd}\n"
                f"STDOUT: {add_result.stdout}\nSTDERR: {add_result.stderr}\nERROR: {add_result.error}"
            )
        return {
            "exit_code": add_result.exit_code,
            "stdout": add_result.stdout,
            "stderr": add_result.stderr,
            "error": add_result.error,
        }

    def create_run_agent_commands(self, model_name: str) -> list[dict]:
        if not model_name:
            raise ValueError("Model name cannot be empty.")


        # Load optional env_vars.json for task-specific env vars (e.g. faketime)
        run_env_vars = {
            "SERP_API_URL": self.run_config.serper_api_url,
            "SERP_DEV_KEY": self.run_config.serper_api_key,
            "SERPER_API_KEY": self.run_config.serper_api_key,
        }
        env_vars_path = self.task_dir / "environment" / "env_vars.json"
        if env_vars_path.exists():
            run_env_vars = json.loads(env_vars_path.read_text())
            print(f"[setup] Loaded {len(run_env_vars)} env vars from env_vars.json")
        env = dict(run_env_vars)  # inject task-specific env vars (e.g. faketime)
        instruction = self._task_config.get("prompt", {}).get("text", "")
        escaped_instruction = shlex.quote(instruction.strip())
        return [
            {
                "command": (
                    f"openclaw agent "
                    f"--agent {OPENCLAW_AGENT_NAME} "
                    f"--session-id {int(time.time())} "
                    f"--message {escaped_instruction} "
                    f"--thinking highest "
                    "2>&1 </dev/null | tee /logs/agent/openclaw.txt"
                ),
                "env": env,
                "cwd": '/installed-agent',
                "timeout": self.run_config.run_cmd_timeout,
                "wait_by_polling": True,
                "poll_interval": 5.0,  # poll every 5 seconds to check if the process is still running
            },
        ]

    async def run(self, **run_kwargs) -> EnvCallResult:
        self.run_config = OpenCLAWSynthRunConfig.model_validate(run_kwargs)

        ## 1. setup
        setup_result = await self.setup(self.run_config)

        ## 2. run
        _start_time = time.time()
        _command_history = []
        for i, exec_input in enumerate(
            self.create_run_agent_commands(self.run_config.llm_args.model_id)
        ):
            env = exec_input['env'] if 'env' in exec_input else {}
            if self.run_config.extra_run_env:
                env = dict(env) if env else {}
                env.update(self.run_config.extra_run_env)

            result = await self.sandbox.exec(
                command=exec_input['command'],
                cwd=exec_input['cwd'] if 'cwd' in exec_input else None,
                env=env,
                timeout=exec_input['timeout'] if 'timeout' in exec_input else 120,
                wait_by_polling=exec_input['wait_by_polling'] if 'wait_by_polling' in exec_input else False,
                poll_interval=exec_input['poll_interval'] if 'poll_interval' in exec_input else 0.1,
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
        if reward <= 0.0:
            reward = -self._success_reward
        else:
            reward = self._success_reward
        return EnvCallResult(data={
            "setup_result": setup_result,
            "reward": reward,
            "total_time": total_time,
            "command_history": _command_history,
        })



def create_env(sandbox):
    """Factory function for use with DirectEnvInstanceConfig.

    Called as: create_env(sandbox)
    All kwargs are forwarded to OpenCLAWSynthRunConfig.
    """
    return OpenCLAWSynthEnv(sandbox)