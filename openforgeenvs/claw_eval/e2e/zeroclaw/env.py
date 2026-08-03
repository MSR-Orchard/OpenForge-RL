import json
import os
import time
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


class ZeroCLAWEvalRunConfig(BaseModel):
    tasks_dir: str          # path in main machine (not in sandbox)
    task_name: str
    llm_args: LLMConfig
    judge_base_url: str
    judge_api_key: str
    judge_model_id: str
    serper_api_url: str = 'https://google.serper.dev/search'
    serper_api_key: str = ''

    run_cmd_timeout: int = 1800  # seconds
    install_cmd_timeout: int = 300  # seconds
    extra_run_env: dict[str, str] | None = None


class EnvCallResult:
    """Mimics the interface of sandbox.call() result so rollout_core can use .data uniformly."""
    def __init__(self, data: dict):
        self.data = data


class ZeroCLAWEvalEnv:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: ZeroCLAWEvalRunConfig = None

        self._success_reward = 10.0
        self._step_penalty = -0.1
        return

    async def _run_verifier(self) -> float:
        """Agent run already outputs results to /logs/verifier/result.json, so just read and parse it."""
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

    async def _cleanup_verifier(self):
        """Remove test files and verifier logs so the agent cannot inspect them."""
        return
    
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
        return Path(__file__).parent / "install.sh.j2"
    
    async def setup(self, config: ZeroCLAWEvalRunConfig) -> dict:
        ## load instruction and tests
        self.tasks_dir = Path(config.tasks_dir)
        if not self.tasks_dir.exists():
            raise FileNotFoundError(f"Tasks directory not found: {self.tasks_dir}")
        
        task_fpath = self.tasks_dir / config.task_name
        task_fpath = f"{task_fpath}.tar.gz"  # expected to be prezipped
        if not os.path.exists(task_fpath):
            raise FileNotFoundError(f"Task tar not found: {task_fpath}")
        
        ## install agent
        ## TODO: for speed/robustness purposes agent installation SHOULD BE DONE during docker
        ## image built stage. However for tb2 each task image is ALREADY built/specified.
        ## so for simplicity we do it dynamically here
        await self.sandbox.exec(command="mkdir -p /installed-agent")
        await self.sandbox.exec(command="mkdir -p /logs/agent")
        await self.sandbox.exec(command="mkdir -p /logs/verifier")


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

        # upload helper script to install CLAWEval, which is used inside install.sh
        claweval_install_sh_path = Path(__file__).parent / "install_claweval.sh"
        if not claweval_install_sh_path.exists():
            raise FileNotFoundError(f"CLAWEval install script not found: {claweval_install_sh_path}")
        await self.sandbox.upload_file(
            local_path=claweval_install_sh_path,
            remote_path="/installed-agent/install_claweval.sh",
        )
        await self.sandbox.exec(command="chmod +x /installed-agent/install_claweval.sh")
        # upload local serper patch
        patch_path = Path(__file__).parent / "helpers" / "serper.patch"
        if not patch_path.exists():
            raise FileNotFoundError(f"Serper patch not found: {patch_path}")
        await self.sandbox.upload_file(
            local_path=patch_path,
            remote_path="/installed-agent/serper.patch",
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
            judge_base_url=config.judge_base_url,
            judge_api_key=config.judge_api_key,
            judge_model_id=config.judge_model_id,
        )
        await self.sandbox.upload_content(
            content=claweval_model_config.encode(),
            remote_path="/installed-agent/model_config.yaml",
        )

        # 3. upload task files
        await self.sandbox.exec(command="mkdir -p /installed-agent/tasks")
        await self.sandbox.upload_file(
            local_path=task_fpath,
            remote_path=f"/installed-agent/tasks/{config.task_name}.tar.gz",
        )
        # untar
        result = await self.sandbox.exec(
            command=f"tar -xzf /installed-agent/tasks/{config.task_name}.tar.gz -C /installed-agent/tasks/",
            timeout=30,
        )

        ## 4. upload helper scripts for adapting zeroclaw output to claw-eval
        helper_files_dir = Path(__file__).parent / "helpers"
        for helper_script in helper_files_dir.glob("*"):
            if helper_script.is_file():
                if helper_script.name in ["serper.patch"]:  # already uploaded
                    continue
                await self.sandbox.upload_file(
                    local_path=helper_script,
                    remote_path=f"/installed-agent/{helper_script.name}",
                )
        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "error": result.error,
        }

    def create_run_agent_commands(self, task_name: str, model_name: str) -> list[dict]:
        if not model_name:
            raise ValueError("Model name cannot be empty.")

        env = {
            "SERP_API_URL": self.run_config.serper_api_url,
            "SERP_DEV_KEY": self.run_config.serper_api_key,
            "SERPER_API_KEY": self.run_config.serper_api_key,
        }
        task_dir = os.path.join("/installed-agent/tasks", task_name)
        return [
            {
                "command": (
                    '. "$HOME/.cargo/env"; '
                    f"python run_task.py "
                    f"--task {task_dir}/task.yaml "
                    f"--config /installed-agent/model_config.yaml "
                    f"--output-path /logs/verifier/result.json "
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
        self.run_config = ZeroCLAWEvalRunConfig.model_validate(run_kwargs)

        ## 1. setup
        setup_result = await self.setup(self.run_config)

        ## 2. run
        _start_time = time.time()
        _command_history = []
        for i, exec_input in enumerate(
            self.create_run_agent_commands(self.run_config.task_name, self.run_config.llm_args.model_id)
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
    All kwargs are forwarded to ZeroCLAWEvalEnvConfig.
    """
    return ZeroCLAWEvalEnv(sandbox)