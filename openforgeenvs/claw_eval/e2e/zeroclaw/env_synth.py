"""
Used for running on our SYNTHESZIED tasks, which is a hybrid structure bewteen TB2 and claw-eval
"""
import json
import os
import time
import yaml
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


class ZeroCLAWSynthRunConfig(BaseModel):
    task_dir: str          # path in main machine (not in sandbox)
    llm_args: LLMConfig
    serper_api_url: str = 'https://google.serper.dev/search'
    serper_api_key: str = ''

    run_cmd_timeout: int = 1800  # seconds
    install_cmd_timeout: int = 300  # seconds
    extra_run_env: dict[str, str] | None = None


class EnvCallResult:
    """Mimics the interface of sandbox.call() result so rollout_core can use .data uniformly."""
    def __init__(self, data: dict):
        self.data = data


class ZeroCLAWSynthEnv:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: ZeroCLAWSynthRunConfig = None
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
        return {
            "version": "ef770f15b91136664222c77bd5611e3706befae8",
            "prebuilt_binary": "data/zeroclaw",
            # "claweval_version": "bdc2eb5",
            "claweval_version": "0543559", # 0409 version with more tasks
        }

    def _setup_env_vars(self) -> dict[str, str]:
        """Environment variables during setup()."""
        return {"DEBIAN_FRONTEND": "noninteractive"}

    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).parent / "install_synth.sh.j2"
    
    async def setup(self, config: ZeroCLAWSynthRunConfig) -> dict:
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

        # install ZeroCLAW
        # 1. install ZeroCLAW using the install.sh.j2 template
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

        ## if we are using prebuilt binaries, upload it
        ## otherwise, build from scratch
        prebuilt_binary_path = self._install_template_variables.get("prebuilt_binary")
        if prebuilt_binary_path:
            prebuilt_binary_path = Path(__file__).parent / prebuilt_binary_path
            if not prebuilt_binary_path.exists():
                raise FileNotFoundError(f"Prebuilt binary specified but not found: {prebuilt_binary_path}")
            await self.sandbox.upload_content(
                content=prebuilt_binary_path.read_bytes(),
                remote_path="/installed-agent/zeroclaw",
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

        # 2. change the config.toml with updated LLM config 
        claweval_model_config_tmpl_path = Path(__file__).parent / "model_config.yaml.j2"
        if not claweval_model_config_tmpl_path.exists():
            raise FileNotFoundError(f"CLAWEval model config template not found: {claweval_model_config_tmpl_path}")
        claweval_model_config_template = env.from_string(claweval_model_config_tmpl_path.read_text())
        claweval_model_config = claweval_model_config_template.render(
            model_id=config.llm_args.model_id,
            base_url=config.llm_args.base_url,
            api_key=config.llm_args.api_key,
            judge_base_url='empty',
            judge_api_key='empty',
            judge_model_id='empty',
        )
        await self.sandbox.upload_content(
            content=claweval_model_config.encode(),
            remote_path="/installed-agent/model_config.yaml",
        )

        # 3. upload task yaml file
        await self.sandbox.exec(command="mkdir -p /installed-agent/task")
        await self.sandbox.upload_file(
            local_path=task_yaml_fpath,
            remote_path=f"/installed-agent/task/task.yaml",
        )

        ## 4. upload helper scripts for adapting zeroclaw output to claw-eval
        helper_files_dir = Path(__file__).parent / "helpers_synth"
        for helper_script in helper_files_dir.glob("*"):
            if helper_script.is_file():
                await self.sandbox.upload_file(
                    local_path=helper_script,
                    remote_path=f"/installed-agent/{helper_script.name}",
                )

        ## 5. run post_setup.sh if it exists (e.g. start mock services, activate faketime)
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
            )
            if svc_result.exit_code != 0:
                raise RuntimeError(
                    f"post_setup.sh failed with exit code {svc_result.exit_code}. "
                    f"STDOUT: {svc_result.stdout}\nSTDERR: {svc_result.stderr}\nERROR: {svc_result.error}"
                )
            else:
                print("[setup] post_setup.sh completed successfully.")

        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "error": result.error,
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
        return [
            {
                "command": (
                    '. "$HOME/.cargo/env"; '
                    f"python run_task.py "
                    f"--task /installed-agent/task/task.yaml "
                    f"--config /installed-agent/model_config.yaml "
                    "2>&1 </dev/null | tee /logs/agent/zeroclaw.txt"
                ),
                "env": env,
                "cwd": '/installed-agent',
                "timeout": self.run_config.run_cmd_timeout,
                "wait_by_polling": True,
                "poll_interval": 5.0,  # poll every 5 seconds to check if the process is still running
            },
        ]

    async def run(self, **run_kwargs) -> EnvCallResult:
        self.run_config = ZeroCLAWSynthRunConfig.model_validate(run_kwargs)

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
    All kwargs are forwarded to ZeroCLAWSynthRunConfig.
    """
    return ZeroCLAWSynthEnv(sandbox)