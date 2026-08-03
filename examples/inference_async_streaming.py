"""Streaming inference runner — drop-in replacement for inference_async.py
for inference-only workloads (do NOT use for RL training, which still needs
the batch-synchronous rollout_async path).

Same CLI signature, same dataset loading, same per-trajectory save format
(result.json / trajectory.pkl / trajectory.html under {base_save_dir}/{gid}/),
same overall_result.json output. The only behavioural change is **how**
n_parallel rollouts are dispatched.

inference_async.py:
    batches of n_parallel are dispatched together; the WHOLE batch must
    finish before the next batch starts → if one task takes 40 min and the
    others take 2 min, ~47 workers sit idle for 38 minutes.

inference_async_streaming.py (this file):
    all rollouts are spawned at once; an asyncio.Semaphore caps in-flight
    count at n_parallel; whenever any task finishes the next pending one
    starts immediately. Each task's trajectory is persisted as soon as it
    completes (better checkpointing than batch-end persistence). Engine
    cleanup happens once at the end.

CLI args + env var hooks are identical to inference_async.py — the inference
run script can swap binary names without any other change.
"""
import os
import asyncio
import pickle
import typer
import json
import time

from typing import Annotated, Optional
from datasets import load_dataset
from tqdm.asyncio import tqdm_asyncio

# Reuse all the existing rollout primitives from rollout_core. We import the
# underscore-prefixed helpers explicitly — they're "private" by convention
# but stable and used by rollout_async too; reimplementing them here would
# be a maintenance hazard since training/eval need to stay aligned on
# Trajectory shape, timeout semantics, and engine close behaviour.
from openforgerl.rollout_core import (
    AsyncOpenAIAPIEngine,
    DirectEnvInstanceConfig,
    PipelineEnvInstanceConfig,
    ReACTAgent,
    Trajectory,
    _aclose_llm_engines,
    _rollout_single_direct_async,
    _rollout_single_pipeline_async,
    _with_task_timeout,
    parse_env_config,
    rollout_single_async,
)
# NOTE (openforgerl-dev): vllm_proxy lives in the openforgerl.proxy package here;
# azure-modal rx_dev still has it as the flat openforgerl.vllm_proxy module.
from openforgerl.proxy.vllm_proxy import vLLMEngineProxyClient, run_vllm_proxy_server_mp
from openforgerl.render_utils import render_single_trajectory_to_html


app = typer.Typer()


# -------------------------------------------------------------------------
# task_id extraction + config builders: byte-for-byte same as inference_async.py
# (kept inline so swapping binaries doesn't require importing across files)
# -------------------------------------------------------------------------

def get_task_id_from_sample(sample):
    data_source = sample['data_source']
    maybe_task_id = sample['extra_info'].get('task_id', None)
    if maybe_task_id is not None:
        return maybe_task_id

    if data_source in ['terminalbench2.0', 'terminalbenchpro', 'onlinem2w']:
        env_instance_config = sample['extra_info']['env_instance_config']
        if 'env_make_config' in env_instance_config:
            make_config = env_instance_config['env_make_config']
            if 'task_id' in make_config:
                return str(make_config['task_id'])
            return os.path.basename(make_config['task_dir'])
        elif 'env_run_config' in env_instance_config:
            return os.path.basename(env_instance_config['env_run_config']['task_dir'])
        else:
            raise ValueError(f"Neither env_instance_config nor env_run_config found in extra_info for sample {sample}")
    else:
        raise NotImplementedError(f"Cannot get task_id for data_source {data_source} from sample {sample}")


def _create_env_agent_configs(
    val_dset,
    llm_base_url: str,
    llm_model_id: str,
    llm_api_key: str,
    max_input_tokens: int,
    max_tokens: int,
    temperature: float,
    agent_max_history: int,
    agent_hist_use_actionable_text: bool,
    agent_use_thinking_model: bool,
    n_samples: int = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    agent_context_num_screenshots: Optional[int] = None,
):
    env_configs = []
    llm_agents = []
    llm_engines = []
    task_ids = []
    for sample in val_dset:
        exinfo = sample['extra_info']

        config_dict = exinfo['env_instance_config']
        env_config = parse_env_config(config_dict)
        env_configs.append(env_config)

        llm_agent = ReACTAgent(
            max_history=agent_max_history,
            hist_use_actionable_text=agent_hist_use_actionable_text,
            use_thinking_model=agent_use_thinking_model,
            context_num_screenshots=agent_context_num_screenshots,
            # PORT NOTE (openforgerl-dev only). In azure-modal rx_dev the ReACTAgent
            # per-step feedback block was unconditional and include_raw_obs_text
            # defaulted to True. Here both default OFF so the repo's pre-existing
            # envs (claw_eval, osworld/xvfb, terminal_bench e2e — they publish
            # info['error'] / info['raw_obs'] too) keep their exact prompts. This
            # streaming runner is the molmo/orchard eval path, which REQUIRES the
            # rx_dev prompt format to match the SFT/RL checkpoints, so it opts in
            # explicitly. Keep these two in sync with
            # examples/verl/train_onlinem2w_molmo_qwen3vl_8b_balanced_s30.sh.
            env_step_feedback=True,
            include_raw_obs_text=True,
        )
        llm_agents.append(llm_agent)

        gen_kwargs = {
            'max_input_tokens': max_input_tokens,
            'max_completion_tokens': max_tokens,
            'temperature': temperature,
        }
        # top_p is splatted straight into chat.completions.create; only send it
        # when explicitly set so default (greedy / no nucleus) runs are unchanged.
        if top_p is not None:
            gen_kwargs['top_p'] = top_p
        # top_k is non-standard OpenAI; vLLM accepts it via extra_body.
        if top_k is not None:
            gen_kwargs['extra_body'] = {**gen_kwargs.get('extra_body', {}), 'top_k': top_k}
        # PORT NOTE (openforgerl-dev only): azure-modal rx_dev also had an
        # engine_kind='sglang_native' branch (client-side apply_chat_template +
        # SGLang /generate). Only the vLLM / OpenAI-compatible path is carried
        # over here, so the engine choice is unconditional.
        llm_engine = AsyncOpenAIAPIEngine(
            base_url=llm_base_url,
            model_id=llm_model_id,
            api_key=llm_api_key,
            gen_kwargs=gen_kwargs,
        )
        llm_engines.append(llm_engine)
        task_ids.append(get_task_id_from_sample(sample))

        if n_samples is not None and len(env_configs) >= n_samples:
            print(f"Reached n_samples={n_samples}, stopping config gathering.")
            break
    return env_configs, llm_agents, llm_engines, task_ids


def _create_pipeline_env_configs(
    val_dset,
    proxy_server_url: str,
    llm_base_url: str,
    llm_model_id: str,
    llm_api_key: str,
    max_input_tokens: int,
    max_tokens: int,
    temperature: float,
    n_samples: int = None
):
    env_configs = []
    llm_proxy_clients = []
    task_ids = []
    for sample in val_dset:
        exinfo = sample['extra_info']

        config_dict = exinfo['env_instance_config']
        env_config = parse_env_config(config_dict)
        env_config.env_run_config['llm_args']['max_input_tokens'] = max_input_tokens
        env_config.env_run_config['llm_args']['max_tokens'] = max_tokens
        env_config.env_run_config['llm_args']['temperature'] = temperature
        env_configs.append(env_config)

        llm_proxy_client = vLLMEngineProxyClient(
            proxy_server_url=proxy_server_url,
            engine_base_url=llm_base_url.replace("/v1/", "").replace("/v1", ""),
            model_id=llm_model_id,
            api_key=llm_api_key,
            max_input_tokens=env_config.env_run_config["llm_args"]["max_input_tokens"],
            max_tokens=env_config.env_run_config["llm_args"]["max_tokens"],
            temperature=env_config.env_run_config["llm_args"]["temperature"]
        )
        llm_proxy_clients.append(llm_proxy_client)
        task_ids.append(get_task_id_from_sample(sample))

        if n_samples is not None and len(env_configs) >= n_samples:
            print(f"Reached n_samples={n_samples}, stopping config gathering.")
            break

    llm_proxy_clients[0].set_base_urls([llm_base_url.replace("/v1/", "").replace("/v1", "")])
    return env_configs, llm_proxy_clients, task_ids


# -------------------------------------------------------------------------
# Streaming dispatch
# -------------------------------------------------------------------------

def _save_one_trajectory(traj: Trajectory, base_save_dir: str) -> tuple[int, int]:
    """Persist a single trajectory's result.json + trajectory.pkl + trajectory.html.

    Returns (success_count, error_count) — 0/1 each. Per-trajectory failures
    in the save itself (disk full, bad pickle, etc) are caught + logged so a
    single bad save can't take down the rest of the run. Equivalent to one
    iteration of inference_async._save_trajectory_batch — extracted so the
    streaming worker can call it the moment a trajectory finishes, rather
    than waiting for an entire batch.
    """
    try:
        traj_save_dir = os.path.join(base_save_dir, traj.gid)
        os.makedirs(traj_save_dir, exist_ok=True)
        result = {
            "len(io_pairs)": len(traj.io_pairs),
            "tid": traj.tid,
            "gid": traj.gid,
            "make_config": traj.make_config,
            "reset_config": traj.reset_config,
            "create_sandbox_args": traj.create_sandbox_args,
            "timing": traj.timing,
        }
        terminal_reward = -100.0
        error = False
        success = False
        if len(traj.io_pairs) > 0:
            terminal_reward = traj.io_pairs[-1].get("reward", 0)
            success = terminal_reward > 0
        else:
            error = True
        result["terminal_reward"] = terminal_reward
        result["success"] = success
        result["error"] = error
        with open(os.path.join(traj_save_dir, "result.json"), "w") as fwrite:
            json.dump(result, fwrite, indent=4)

        with open(os.path.join(traj_save_dir, "trajectory.pkl"), "wb") as fwrite:
            pickle.dump(traj, fwrite)

        render_single_trajectory_to_html(
            traj, os.path.join(traj_save_dir, "trajectory.html")
        )

        return (1 if success else 0), (1 if error else 0)
    except Exception as exc:
        print(f"[WARN] failed to save trajectory gid={getattr(traj, 'gid', '?')}: {exc}", flush=True)
        return 0, 1


def _load_existing_task_result(base_save_dir: str, gid: str) -> Optional[dict]:
    """Return a previously-saved per-task result.json (for resume), or None.

    The per-task folder name is the deterministic task id (gid), so across
    runs the same task always maps to the same `base_save_dir/{gid}/result.json`.
    A corrupt/half-written file is treated as "not done" so it gets re-run.
    """
    fpath = os.path.join(base_save_dir, gid, "result.json")
    if not os.path.exists(fpath):
        return None
    try:
        with open(fpath) as fread:
            return json.load(fread)
    except Exception:
        return None


def _build_rollout_coro(env_config, llm_agent, llm_engine, gid, per_task_timeout):
    """Pick the right single-rollout coroutine for this env_config type and
    wrap it with per_task_timeout if requested. Same dispatch as
    rollout_core.rollout_async — kept in lockstep so streaming and batch
    paths run identical rollout code per-task.
    """
    if isinstance(env_config, PipelineEnvInstanceConfig):
        coro = _rollout_single_pipeline_async(llm_engine, env_config, group_id=gid)
    elif isinstance(env_config, DirectEnvInstanceConfig):
        coro = _rollout_single_direct_async(llm_engine, env_config, llm_agent, group_id=gid)
    else:
        coro = rollout_single_async(llm_engine, env_config, llm_agent, group_id=gid)
    if per_task_timeout is not None:
        coro = _with_task_timeout(coro, per_task_timeout, env_config, gid)
    return coro


async def _rollout_streaming(
    env_configs,
    llm_engines,
    llm_agents,
    task_ids,
    *,
    n_parallel: int,
    base_save_dir: str,
    per_task_timeout: Optional[float],
    resume: bool = True,
    progress_print_every: int = 10,
) -> tuple[int, int, int]:
    """Stream rollouts through a semaphore-bounded worker pool.

    All N rollouts are scheduled as asyncio tasks up front; each task waits
    on a Semaphore(n_parallel) before doing real work, then saves its own
    trajectory and releases the slot. Whenever any task finishes, the next
    pending one starts immediately — no "batch barrier".

    Returns (total_success, total_errors, total_done) — same shape as the
    batched aggregator in inference_async.py.
    """
    assert len(env_configs) == len(llm_engines) == len(llm_agents) == len(task_ids), \
        f"Unequal length: {len(env_configs)=}, {len(llm_engines)=}, {len(llm_agents)=}, {len(task_ids)=}"

    sem = asyncio.Semaphore(n_parallel)
    counters = {"success": 0, "error": 0, "done": 0, "in_flight": 0, "skipped": 0}
    n_total = len(env_configs)

    async def _run_one(env_config, llm_engine, llm_agent, gid):
        # Per-task resume: skip tasks that already produced a *non-error*
        # trajectory so a restart doesn't re-spend a (paid) browser session on
        # work already done. Errored results (error==True, e.g. empty io_pairs
        # from a transient session/timeout failure) are intentionally re-run.
        if resume:
            existing = _load_existing_task_result(base_save_dir, gid)
            if existing is not None and not existing.get("error", False):
                counters["success"] += 1 if existing.get("success") else 0
                counters["done"] += 1
                counters["skipped"] += 1
                return None
        async with sem:
            counters["in_flight"] += 1
            try:
                coro = _build_rollout_coro(env_config, llm_agent, llm_engine, gid, per_task_timeout)
                try:
                    traj = await coro
                except Exception as exc:
                    # rollout_single_async already catches EnvError internally
                    # and builds an error trajectory; this except is the
                    # belt-and-suspenders catch-all for anything else
                    # (CancelledError after per_task_timeout, etc).
                    print(f"[WARN] rollout gid={gid} raised {type(exc).__name__}: {exc}", flush=True)
                    import traceback as _tb
                    traj = Trajectory(
                        gid=gid,
                        make_config=getattr(env_config, "env_make_config", {}) or {},
                        reset_config=getattr(env_config, "env_reset_config", {}) or {},
                        create_sandbox_args=(
                            env_config.create_sandbox_args.model_dump()
                            if hasattr(env_config, "create_sandbox_args") else {}
                        ),
                        meta_reward_config=(
                            env_config.meta_reward_config.model_dump()
                            if hasattr(env_config, "meta_reward_config") else {}
                        ),
                    )
                    traj.error = _tb.format_exc()
                    traj.timing[f"error/{type(exc).__name__}"] = 1
            finally:
                counters["in_flight"] -= 1

        # Save outside the semaphore so disk I/O doesn't block another
        # rollout from starting. _save_one_trajectory is sync but cheap.
        s, e = _save_one_trajectory(traj, base_save_dir)
        counters["success"] += s
        counters["error"] += e
        counters["done"] += 1

        # Periodic running-totals print for log-readability; tqdm already
        # shows the live progress bar but logs need plaintext checkpoints.
        if counters["done"] % progress_print_every == 0 or counters["done"] == n_total:
            print(
                f"[checkpoint] done={counters['done']}/{n_total} "
                f"success={counters['success']} error={counters['error']} "
                f"skipped(resumed)={counters['skipped']} "
                f"in_flight={counters['in_flight']}",
                flush=True,
            )
        return traj

    tasks = [
        asyncio.create_task(_run_one(*args))
        for args in zip(env_configs, llm_engines, llm_agents, task_ids)
    ]
    try:
        await tqdm_asyncio.gather(*tasks)
    finally:
        # Engines are closed once at the very end of the run — unlike the
        # batched path which closes after each batch. AsyncOpenAIAPIEngine
        # close is idempotent so this is safe even if some tasks errored.
        await _aclose_llm_engines(llm_engines)

    return counters["success"], counters["error"], counters["done"]


def full_rollout(
    val_dset,
    llm_base_url: str,
    llm_model_id: str,
    llm_api_key: str,
    max_input_tokens: int,
    max_tokens: int,
    temperature: float,
    agent_max_history: int,
    agent_hist_use_actionable_text: bool,
    agent_use_thinking_model: bool,
    base_save_dir: str,
    n_parallel: int = 128,
    n_samples: int = None,
    per_task_timeout: Optional[float] = 1800.0,
    use_vllm_proxy: bool = False,
    proxy_server_ip: str = None,
    proxy_server_port: int = None,
    resume: bool = True,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    agent_context_num_screenshots: Optional[int] = None,
):
    """Drop-in replacement for inference_async.full_rollout — identical
    signature and identical overall_result.json output. The only difference
    is the dispatch model (streaming semaphore vs batched gather)."""
    overall_result_fpath = os.path.join(base_save_dir, "result.json")
    if os.path.exists(overall_result_fpath):
        print(f'{overall_result_fpath} found, skipping rollout')
        return

    if use_vllm_proxy:
        proxy_server_url = f"http://{proxy_server_ip}:{proxy_server_port}"
        env_configs, llm_engines, task_ids = _create_pipeline_env_configs(
            val_dset,
            proxy_server_url=proxy_server_url,
            llm_base_url=llm_base_url,
            llm_model_id=llm_model_id,
            llm_api_key=llm_api_key,
            max_input_tokens=max_input_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            n_samples=n_samples
        )
        llm_agents = [None] * len(env_configs)
    else:
        env_configs, llm_agents, llm_engines, task_ids = _create_env_agent_configs(
            val_dset,
            llm_base_url=llm_base_url,
            llm_model_id=llm_model_id,
            llm_api_key=llm_api_key,
            max_input_tokens=max_input_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            agent_max_history=agent_max_history,
            agent_hist_use_actionable_text=agent_hist_use_actionable_text,
            agent_use_thinking_model=agent_use_thinking_model,
            n_samples=n_samples,
            top_p=top_p,
            top_k=top_k,
            agent_context_num_screenshots=agent_context_num_screenshots,
        )
    print(f"Created {len(env_configs)} env configs, llm agents, and llm engines.")
    print(f"Starting STREAMING rollout for {len(env_configs)} environments (n_parallel={n_parallel})...")
    _start_time = time.time()

    _total_success, _total_errors, _total_done = asyncio.run(
        _rollout_streaming(
            env_configs=env_configs,
            llm_engines=llm_engines,
            llm_agents=llm_agents,
            task_ids=task_ids,
            n_parallel=n_parallel,
            base_save_dir=base_save_dir,
            per_task_timeout=per_task_timeout,
            resume=resume,
        )
    )

    _total_time = time.time() - _start_time
    if use_vllm_proxy:
        server_status = llm_engines[0].get_status()
        print(f"vLLM proxy server status after rollout: {server_status}")

    print(
        f"Success rate: {_total_success}/{_total_done} "
        f"Error rate: {_total_errors}/{_total_done} "
        f"Saved {_total_done} trajectories to {base_save_dir}"
    )
    overall_result = {
        'success_rate': (_total_success / _total_done) if _total_done else 0.0,
        'error_rate': (_total_errors / _total_done) if _total_done else 0.0,
        'n_trajectories': _total_done,
        'total_time (m)': _total_time / 60.0,
    }
    with open(overall_result_fpath, "w") as fwrite:
        json.dump(overall_result, fwrite, indent=4)

    print(f"Sleeping 60s between repeats to allow kubelet GC...")
    time.sleep(60)
    return


def load_val_dataset(parquet_fpath: str):
    dset = load_dataset("parquet", data_files=parquet_fpath, split="train")
    print(f"Loaded dataset with {len(dset)} samples from {parquet_fpath}")
    return dset


@app.command()
def main(
    dset_fpath: Annotated[str, typer.Option(help="Path to the validation dataset parquet file.")],
    llm_base_url: Annotated[str, typer.Option(help="Base URL for the LLM API engine.")],
    llm_model_id: Annotated[str, typer.Option(help="Model ID to use for the LLM engine.")],
    llm_api_key: Annotated[str, typer.Option(help="API key for the LLM engine.")],
    max_input_tokens: Annotated[int, typer.Option(help="Maximum input tokens for the LLM engine.")],
    max_tokens: Annotated[int, typer.Option(help="Maximum output tokens for the LLM engine.")],
    temperature: Annotated[float, typer.Option(help="Temperature for the LLM engine.")],
    agent_max_history: Annotated[int, typer.Option(help="Maximum history length for the ReACT agent.")],
    agent_hist_use_actionable_text: Annotated[bool, typer.Option(help="Whether the agent should use only actionable text from history.")],
    base_save_dir: Annotated[str, typer.Option(help="Base directory to save rollout trajectories and results.")],
    agent_use_thinking_model: Annotated[bool, typer.Option(help="Use the env-provided output instruction for thinking models.")] = False,
    top_p: Annotated[Optional[float], typer.Option(help="Nucleus sampling top_p. If unset, not sent to the API (server default).")] = None,
    top_k: Annotated[Optional[int], typer.Option(help="Top-k sampling (sent via extra_body for vLLM). If unset, not sent.")] = None,
    n_repeats: Annotated[int, typer.Option(help="Number of times to repeat the full rollout process.")] = 3,
    n_parallel: Annotated[int, typer.Option(help="Max concurrent rollouts in flight at any moment (semaphore cap).")] = 128,
    n_samples: Annotated[Optional[int], typer.Option(help="Number of task samples to rollout. If not set, roll out all tasks in the base directory.")] = None,
    per_task_timeout: Annotated[Optional[float], typer.Option(help="Timeout for each task rollout.")] = None,
    use_vllm_proxy: Annotated[bool, typer.Option(help="Whether to use the pipeline with vLLM proxy. If False, will directly use AsyncOpenAIAPIEngine for rollouts.")] = False,
    vllm_proxy_port: Annotated[int, typer.Option(help="Port number for the vLLM proxy server. Only used if use_vllm_proxy is True.")] = 12690,
    resume: Annotated[bool, typer.Option(help="Per-task resume: skip tasks that already have a non-error result.json (re-runs errored ones). --no-resume re-runs everything and overwrites.")] = True,
    agent_context_num_screenshots: Annotated[Optional[int], typer.Option(help="Keep image_url on only the most-recent N user turns (older turns keep text only). Unset = keep all screenshots. OpenWebRL native = 1.")] = None,
):
    proxy_server_ip, proxy_server_port = None, None
    if use_vllm_proxy:
        proxy_server_ip, proxy_server_port, proxy_log_fpath = run_vllm_proxy_server_mp("0.0.0.0", vllm_proxy_port)
        print(f"started vLLM proxy server, logs at {proxy_log_fpath}")

    val_dset = load_val_dataset(dset_fpath)
    print(f'=== Starting STREAMING rollout loop with {dset_fpath} ===')
    for repeat_idx in range(n_repeats):
        print(f"=== Starting rollout repeat {repeat_idx+1}/{n_repeats} ===")
        full_rollout(
            val_dset,
            llm_base_url=llm_base_url,
            llm_model_id=llm_model_id,
            llm_api_key=llm_api_key,
            max_input_tokens=max_input_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            agent_max_history=agent_max_history,
            agent_hist_use_actionable_text=agent_hist_use_actionable_text,
            agent_use_thinking_model=agent_use_thinking_model,
            base_save_dir=os.path.join(base_save_dir, f"repeat_{repeat_idx}"),
            n_parallel=n_parallel,
            n_samples=n_samples,
            per_task_timeout=per_task_timeout,
            use_vllm_proxy=use_vllm_proxy,
            proxy_server_ip=proxy_server_ip,
            proxy_server_port=proxy_server_port,
            resume=resume,
            agent_context_num_screenshots=agent_context_num_screenshots,
        )
    return


if __name__ == "__main__":
    app()
