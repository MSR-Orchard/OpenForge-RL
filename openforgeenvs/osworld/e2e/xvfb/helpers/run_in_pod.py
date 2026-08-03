"""In-pod OSWorld task runner (single task, single env).

Shipped into the sandbox pod under /installed-agent/run_in_pod.py. Invoked by
env.py's run() path via `python /installed-agent/run_in_pod.py ...`.

Why this exists
---------------
OSWorld's scripts/python/run_multienv*.py expect to LAUNCH their own desktop VM
via a provider (docker / vmware / aws / azure). In our aks-modal setup the pod
IS the VM: Xvfb + GNOME + the OSWorld FastAPI server are already running on
localhost:5000 by the time this script is invoked. So we skip provider lifecycle
and point the controllers straight at localhost via InPodDesktopEnv.

Agent dispatch
--------------
Different OSWorld agents (PromptAgent, OpenCUAAgent, AutoGLMAgent, ...) live in
different modules and are driven by different `lib_run_single.run_single_example*`
functions. Those upstream runners already encapsulate every per-agent quirk
(predict-tuple arity, agent.step vs env.step, extra predict args, action
munging, etc.), so this script just:
  1. Builds an InPodDesktopEnv.
  2. Imports the agent class by name (AGENT_SPECS) and constructs it, optionally
     injecting `env=` for agents that hold an env reference internally.
  3. Calls the matching `run_single_example_*` via getattr.

Adding a new agent = adding one row to AGENT_SPECS. No loop reimplementation.
"""
from __future__ import annotations

import argparse
import functools
import importlib
import inspect
import json
import logging
import os
import sys
from multiprocessing import Manager

# Make the in-pod OSWorld clone importable.
OSWORLD_ROOT = os.environ.get("OSWORLD_ROOT", "/installed-agent/OSWorld")
if OSWORLD_ROOT not in sys.path:
    sys.path.insert(0, OSWORLD_ROOT)

# Local import — _inpod_env sits next to this file in /installed-agent/.
HELPERS_DIR = os.path.dirname(os.path.abspath(__file__))
if HELPERS_DIR not in sys.path:
    sys.path.insert(0, HELPERS_DIR)

import lib_run_single  # noqa: E402

import _patches  # noqa: E402
from _inpod_env import InPodDesktopEnv  # noqa: E402


logger = logging.getLogger("desktopenv.experiment")


# Registry of supported agents.
#   runner      — attribute name on `lib_run_single` that drives the per-step loop.
#   passes_env  — inject env= into the constructor (OpenCUAAgent etc. hold it).
#   post_import — optional callable(cls) applied after import. Used to monkey-patch
#                 agents whose LLM calls hardcode private URLs / auth env vars
#                 (see helpers/_patches.py).
AGENT_SPECS: dict[str, dict] = {
    "prompt": {
        "module": "mm_agents.agent",
        "class": "PromptAgent",
        "runner": "run_single_example",
        "passes_env": False,
    },
    "kimi": {
        "module": "mm_agents.kimi",
        "class": "KimiAgent",
        "runner": "run_single_example_kimi",
        "passes_env": False,
        "post_import": _patches.patch_kimi,
    },
    "kimi_tc": {
        "module": "mm_agents.kimi_tc",
        "class": "KimiTCAgent",
        "runner": "run_single_example_kimi",
        "passes_env": True,
    },
    "qwen35vl": {
        "module": "mm_agents.qwen35vl_agent",
        "class": "Qwen35VLAgent",
        "runner": "run_single_example",
        "passes_env": False,
    },
    "opencua": {
        "module": "mm_agents.opencua",
        "class": "OpenCUAAgent",
        "runner": "run_single_example_opencua",
        "passes_env": True,
        "post_import": _patches.patch_opencua,
    },
    # Add more here as we validate them (autoglm, mano, ...).
    # Agents with hardcoded URLs should register a patcher in
    # _patches.py and reference it here via `post_import`.
}


def _install_post_setup_hook(env, example_result_dir: str) -> None:
    script = (
        os.environ.get("OSWORLD_POST_SETUP_SCRIPT")
        or os.environ.get("OSWORLD_POST_STARTUP_SCRIPT")
    )
    if not script:
        return

    timeout_raw = (
        os.environ.get("OSWORLD_POST_SETUP_TIMEOUT")
        or os.environ.get("OSWORLD_POST_STARTUP_TIMEOUT")
        or "60"
    )
    try:
        timeout = int(timeout_raw)
    except ValueError as e:
        raise ValueError(
            f"OSWORLD_POST_SETUP_TIMEOUT must be an integer, got {timeout_raw!r}"
        ) from e
    working_dir = (
        os.environ.get("OSWORLD_POST_SETUP_WORKING_DIR")
        or os.environ.get("OSWORLD_POST_STARTUP_WORKING_DIR")
        or None
    )

    script_record_path = os.path.join(example_result_dir, "post_setup_script.sh")
    output_record_path = os.path.join(example_result_dir, "post_setup.log")

    original_reset = env.reset

    @functools.wraps(original_reset)
    def reset_with_post_setup(*args, **kwargs):
        original_reset(*args, **kwargs)

        with open(script_record_path, "w", encoding="utf-8") as f:
            f.write(script)
            if not script.endswith("\n"):
                f.write("\n")

        logger.info(
            "Running post-setup customization script (timeout=%ss, cwd=%s)",
            timeout,
            working_dir or "<default>",
        )
        result = env.controller.run_bash_script(
            script=script,
            timeout=timeout,
            working_dir=working_dir,
        )

        with open(output_record_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "working_dir": working_dir,
                "timeout": timeout,
                "result": result,
            }, ensure_ascii=False, indent=2))
            f.write("\n")

        if not result:
            raise RuntimeError("Post-setup customization script returned no result")
        if result.get("status") != "success" or result.get("returncode") != 0:
            raise RuntimeError(
                "Post-setup customization script failed: "
                f"{json.dumps(result, ensure_ascii=False)}"
            )
        return env._get_obs()

    env.reset = reset_with_post_setup


def _build_agent(agent_type: str, base_kwargs: dict, agent_kwargs: dict, env) -> object:
    if agent_type not in AGENT_SPECS:
        raise ValueError(
            f"Unknown agent_type={agent_type!r}. Supported: {sorted(AGENT_SPECS)}"
        )
    spec = AGENT_SPECS[agent_type]
    module = importlib.import_module(spec["module"])
    cls = getattr(module, spec["class"])

    post_import = spec.get("post_import")
    if post_import is not None:
        post_import(cls)

    init_kwargs = {**base_kwargs, **agent_kwargs}
    if spec["passes_env"]:
        init_kwargs["env"] = env

    # Agent constructors differ — e.g. PromptAgent accepts max_trajectory_length
    # but OpenCUAAgent doesn't. Filter to what the constructor actually takes
    # so the orchestrator can send a superset without blowing up here.
    sig = inspect.signature(cls)
    params = sig.parameters
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if not accepts_var_kwargs:
        init_kwargs = {k: v for k, v in init_kwargs.items() if k in params}

    logger.info("Constructing %s(%s) with kwargs: %s",
                spec["class"], spec["module"], sorted(init_kwargs))
    return cls(**init_kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a single OSWorld task in-pod.")
    # task / result
    p.add_argument("--task-config", required=True, help="Path to OSWorld task JSON.")
    p.add_argument("--result-dir", default="/installed-agent/OSWorld/results")

    # agent selection
    p.add_argument("--agent-type", default="prompt",
                   choices=list(AGENT_SPECS),
                   help="Which OSWorld agent class to instantiate.")
    p.add_argument("--agent-kwargs", default="{}",
                   help="JSON dict of agent-specific constructor kwargs merged "
                        "on top of the common ones (model/max_tokens/etc.).")

    # common kwargs that also flow into the env + args namespace
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--observation-type", default="screenshot",
                   choices=["screenshot", "a11y_tree", "screenshot_a11y_tree", "som"])
    p.add_argument("--action-space", default="pyautogui")
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--sleep-after-execution", type=float, default=3.0)
    p.add_argument("--screen-width", type=int, default=1920)
    p.add_argument("--screen-height", type=int, default=1080)
    p.add_argument("--client-password", default="osworld-public-evaluation")
    p.add_argument("--server-port", type=int, default=5000)
    p.add_argument("--enable-proxy", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="[%(asctime)s %(levelname)s %(name)s] %(message)s",
    )

    with open(args.task_config, "r", encoding="utf-8") as f:
        example = json.load(f)

    # In the AKS-modal path, the uploaded task location is the source of truth.
    # This keeps custom uploaded tasks simple: put the JSON at
    # evaluation_examples/examples/<domain>/<example_id>.json and do not rely on
    # embedded domain/id fields to agree with that destination.
    domain = os.path.basename(os.path.dirname(args.task_config))
    example_id = os.path.splitext(os.path.basename(args.task_config))[0]
    example["domain"] = domain
    example["id"] = example_id

    example_result_dir = os.path.join(
        args.result_dir,
        args.action_space,
        args.observation_type,
        args.model,
        domain,
        example_id,
    )
    os.makedirs(example_result_dir, exist_ok=True)

    env = InPodDesktopEnv(
        server_port=args.server_port,
        action_space=args.action_space,
        screen_size=(args.screen_width, args.screen_height),
        require_a11y_tree=args.observation_type in ["a11y_tree", "screenshot_a11y_tree", "som"],
        client_password=args.client_password,
        enable_proxy=args.enable_proxy,
    )
    _install_post_setup_hook(env, example_result_dir)

    # Common constructor kwargs — _build_agent filters these against each
    # agent class's signature so unsupported ones are dropped silently.
    base_kwargs = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "action_space": args.action_space,
        "observation_type": args.observation_type,
        "client_password": args.client_password,
        "screen_size": (args.screen_width, args.screen_height),
        "max_steps": args.max_steps,
    }
    try:
        agent_kwargs = json.loads(args.agent_kwargs or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"--agent-kwargs is not valid JSON: {e}") from e
    if not isinstance(agent_kwargs, dict):
        raise ValueError("--agent-kwargs must decode to a JSON object")

    agent = _build_agent(args.agent_type, base_kwargs, agent_kwargs, env)

    runner_attr = AGENT_SPECS[args.agent_type]["runner"]
    runner_fn = getattr(lib_run_single, runner_attr)

    with Manager() as manager:
        shared_scores = manager.list()
        try:
            runner_fn(
                agent,
                env,
                example,
                args.max_steps,
                example["instruction"],
                args,
                example_result_dir,
                shared_scores,
            )
        except Exception:
            logger.exception("%s crashed", runner_attr)
            # Make sure there is a result.txt so the verifier produces 0.0
            # rather than hanging on a missing file.
            with open(os.path.join(example_result_dir, "result.txt"), "w") as f:
                f.write("0.0\n")
            return 1
        finally:
            env.close()

        scores = list(shared_scores)

    logger.info("Scores: %s", scores)
    return 0


if __name__ == "__main__":
    sys.exit(main())
