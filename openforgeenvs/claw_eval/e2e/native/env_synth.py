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


class ClawEvalNativeSynthRunConfig(BaseModel):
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


class ClawEvalNativeSynthEnv:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.run_config: ClawEvalNativeSynthRunConfig = None

        self._success_reward = 10.0
        self._step_penalty = -0.1
        return

    async def _run_verifier(self) -> float:
        """Upload tests/ to sandbox, run test.sh, read reward."""
        await self.sandbox.exec("mkdir -p /logs/verifier", timeout=10)  # ensure test and log dirs exist for verifier

        reward_sh = r"""
        cat /logs/agent/claw-eval.txt | grep -oP 'passed:\s+\K\S+' | tail -1 | awk '{print ($1 == "True") ? "1.0" : "0.0"}' || echo ''
        """.strip()
        
        reward_result = await self.sandbox.exec(
            reward_sh,
            timeout=10,
        )
        reward_txt = (reward_result.stdout or "").strip()
        if reward_txt:
            try:
                return float(reward_txt)
            except ValueError:
                pass
        return 0.0

    async def _cleanup_verifier(self):
        return
    
    @property
    def _install_template_variables(self) -> dict[str, str]:
        return {
            # "version": "bdc2eb5",
            "version": "0543559", # 0409 version with more tasks
        }

    def _setup_env_vars(self) -> dict[str, str]:
        """Environment variables during setup()."""
        return {"DEBIAN_FRONTEND": "noninteractive"}

    @property
    def _install_agent_template_path(self) -> Path:
        return Path(__file__).parent / "install.sh.j2"

    async def setup(self, config: ClawEvalNativeSynthRunConfig) -> dict:
        ## load instruction and tests
        self.task_dir = Path(os.path.join(config.tasks_dir, config.task_name))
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


        # install claweval
        # 1. install claweval using the install.sh.j2 template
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

        # 1.1 upload local sandbox patch
        # patch_path = Path(__file__).parent / "helpers_synth" / "local_sandbox.patch"
        patch_path = Path(__file__).parent / "helpers_synth" / "local_sandbox_0409.patch"
        if not patch_path.exists():
            raise FileNotFoundError(f"Local sandbox patch not found: {patch_path}")
        await self.sandbox.upload_file(
            local_path=patch_path,
            remote_path="/installed-agent/local_sandbox.patch",
        )
        patch2_path = Path(__file__).parent / "helpers_synth" / "serper.patch"
        if not patch2_path.exists():
            raise FileNotFoundError(f"Serper patch not found: {patch2_path}")
        await self.sandbox.upload_file(
            local_path=patch2_path,
            remote_path="/installed-agent/serper.patch",
        )

        # 1.2 upload helper script to install CLAWEval, which is used inside install.sh
        claweval_install_sh_path = Path(__file__).parent / "install_claweval.sh"
        if not claweval_install_sh_path.exists():
            raise FileNotFoundError(f"CLAWEval install script not found: {claweval_install_sh_path}")
        await self.sandbox.upload_file(
            local_path=claweval_install_sh_path,
            remote_path="/installed-agent/install_claweval.sh",
        )
        await self.sandbox.exec(command="chmod +x /installed-agent/install_claweval.sh")
        
        # 1.2 run the install.sh and save logs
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

        # 4. Upload synthesized task files into claw-eval's tasks/ directory
        #    claw-eval is cloned at /installed-agent/claw-eval/ and services resolve
        #    env var paths like "tasks/<name>/fixtures/..." relative to that cwd
        task_remote = f"/installed-agent/claw-eval/tasks/{config.task_name}"
        await self.sandbox.exec(command=f"mkdir -p {task_remote}")

        # 4a. Fixtures: environment/fixtures/ → tasks/<name>/fixtures/
        fixtures_dir = self.task_dir / "environment" / "fixtures"
        fixture_rel_paths = []
        if fixtures_dir.exists():
            for file_path in fixtures_dir.rglob("*"):
                if file_path.is_file():
                    rel = file_path.relative_to(fixtures_dir)
                    fixture_rel_paths.append(f"fixtures/{rel}")
                    await self.sandbox.upload_file(
                        local_path=file_path,
                        remote_path=f"{task_remote}/fixtures/{rel}",
                    )

        # 4b. Adapt task.yaml for native claw-eval:
        #   - Rewrite fixture env var paths: task_fixtures/ → tasks/<name>/fixtures/
        #   - Add environment.fixtures list if missing (claw-eval uses it to inject files)
        task_yaml_text = task_yaml_fpath.read_text()
        adapted_yaml = task_yaml_text.replace(
            "task_fixtures/", f"tasks/{config.task_name}/fixtures/"
        )
        # Append fixtures list if we have fixtures and it's not already there
        if fixture_rel_paths and "fixtures:" not in adapted_yaml.split("environment:")[-1]:
            fixtures_yaml = "\n  fixtures:\n" + "".join(
                f"    - {p}\n" for p in fixture_rel_paths
            )
            adapted_yaml = adapted_yaml.replace(
                "environment:\n", f"environment:\n{fixtures_yaml.lstrip(chr(10))}",
            )
        await self.sandbox.upload_content(
            content=adapted_yaml.encode(),
            remote_path=f"{task_remote}/task.yaml",
        )

        # 4c. Tests: tests/ → /tests/ (for GraderWrapper to run test.sh)
        tests_dir = self.task_dir / "tests"
        if tests_dir.exists():
            await self.sandbox.exec(command="mkdir -p /tests")
            for file_path in tests_dir.rglob("*"):
                if file_path.is_file():
                    rel = file_path.relative_to(tests_dir)
                    await self.sandbox.upload_file(
                        local_path=file_path,
                        remote_path=f"/tests/{rel}",
                    )
            await self.sandbox.exec(command="chmod +x /tests/test.sh", timeout=10)
        ## 5. upload helper grader script into the task directory
        grader_helper_file = Path(__file__).parent / "helpers_synth" / "grader.py"
        if not grader_helper_file.exists():
            raise FileNotFoundError(f"Grader helper script not found: {grader_helper_file}")
        await self.sandbox.upload_file(
            local_path=grader_helper_file,
            remote_path=f"{task_remote}/grader.py",
        )

        ## 6. uplaod post_setup.sh script used by grader.py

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
            "CLAW_EVAL_LOCAL_SANDBOX": "1",
            "SERP_API_URL": self.run_config.serper_api_url,
            "SERP_DEV_KEY": self.run_config.serper_api_key,
            "SERPER_API_KEY": self.run_config.serper_api_key,
        }
        task_dir = os.path.join("/installed-agent/claw-eval/tasks", task_name)
        return [
            {
                "command": (
                    "source .venv/bin/activate && "
                    f"claw-eval run --task {task_dir} "
                    f"--config /installed-agent/model_config.yaml --trials 1 --sandbox-tools "
                    "2>&1 </dev/null | tee /logs/agent/claw-eval.txt"
                ),
                "env": env,
                "cwd": "/installed-agent/claw-eval",
                "timeout": self.run_config.run_cmd_timeout,
                "wait_by_polling": True,
                "poll_interval": 5.0,  # poll every 5 seconds to check if the process is still running
            },
        ]

    async def run(self, **run_kwargs) -> EnvCallResult:
        self.run_config = ClawEvalNativeSynthRunConfig.model_validate(run_kwargs)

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
    All kwargs are forwarded to TerminalBenchEnvConfig.
    """
    return ClawEvalNativeSynthEnv(sandbox)