import os
import asyncio
import pickle
import typer
import json
import time

from typing import Annotated, Optional
from datasets import load_dataset
from openforgerl.rollout_core import (
    rollout_async,
    parse_env_config,
    ReACTAgent,
    AsyncOpenAIAPIEngine
)
from openforgerl.proxy.vllm_proxy import vLLMEngineProxyClient, run_vllm_proxy_server_mp
from openforgerl.render_utils import render_single_trajectory_to_html


app = typer.Typer()


def get_task_id_from_sample(sample):
    data_source = sample['data_source']
    maybe_task_id = sample['extra_info'].get('task_id', None)
    if maybe_task_id is not None:
        return maybe_task_id

    if data_source in ['terminalbench2.0', 'terminalbenchpro']:
        env_instance_config = sample['extra_info']['env_instance_config']
        if 'env_make_config' in env_instance_config:
            return os.path.basename(env_instance_config['env_make_config']['task_dir'])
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
    n_samples: int = None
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
            hist_use_actionable_text=agent_hist_use_actionable_text
        )
        llm_agents.append(llm_agent)

        llm_engine = AsyncOpenAIAPIEngine(
            base_url=llm_base_url,
            model_id=llm_model_id,
            api_key=llm_api_key,
            gen_kwargs={
                'max_input_tokens': max_input_tokens,
                'max_completion_tokens': max_tokens,
                'temperature': temperature,
            }
        )
        llm_engines.append(llm_engine)
        # trajectories will be saved as {base_save_dir}/{task_id}/trajectory.pkl
        # to save task_id in Trajectory, for simplicity we use the group_id field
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
            # in case prompt_length / response length is not used by the env.run
            # it can also be forced on the proxy side
            max_input_tokens=env_config.env_run_config["llm_args"]["max_input_tokens"],
            max_tokens=env_config.env_run_config["llm_args"]["max_tokens"],
            temperature=env_config.env_run_config["llm_args"]["temperature"]
        )
        llm_proxy_clients.append(llm_proxy_client)
        # trajectories will be saved as {base_save_dir}/{task_id}/trajectory.pkl
        # to save task_id in Trajectory, for simplicity we use the group_id field
        task_ids.append(get_task_id_from_sample(sample))

        if n_samples is not None and len(env_configs) >= n_samples:
            print(f"Reached n_samples={n_samples}, stopping config gathering.")
            break
    
    llm_proxy_clients[0].set_base_urls([llm_base_url.replace("/v1/", "").replace("/v1", "")])
    return env_configs, llm_proxy_clients, task_ids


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
    base_save_dir: str,
    n_parallel: int = 128,
    n_samples: int = None,
    per_task_timeout: Optional[float] = 1800.0,
    use_vllm_proxy: bool = False,
    proxy_server_ip: str = None,
    proxy_server_port: int = None
):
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
        llm_agents = [None] * len(env_configs)  # not used in pipeline rollout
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
            n_samples=n_samples
        )
    print(f"Created {len(env_configs)} env configs, llm agents, and llm engines.")

    print(f"Starting rollout for {len(env_configs)} environments...")
    all_trajectories = []
    _start_time = time.time()
    for start_idx in range(0, len(env_configs), n_parallel):
        end_idx = min(start_idx + n_parallel, len(env_configs))
        print(f"Rolling out environments {start_idx} to {end_idx-1}...")
        trajectories = asyncio.run(
            rollout_async(
                llm_engines=llm_engines[start_idx:end_idx],
                env_instance_configs=env_configs[start_idx:end_idx],
                llm_agents=llm_agents[start_idx:end_idx],
                group_ids=task_ids[start_idx:end_idx],
                show_progress=True,
                per_task_timeout=per_task_timeout
            )
        )
        all_trajectories.extend(trajectories)
    _total_time = time.time() - _start_time
    if use_vllm_proxy:
        server_status = llm_engines[0].get_status()
        print(f"vLLM proxy server status after rollout: {server_status}")

    ## save these trajectories
    print(f"Rollout completed. Saving trajectories to disk...")
    _total_success = 0
    _total_errors = 0
    for traj in all_trajectories:
        traj_save_dir = os.path.join(base_save_dir, traj.gid)
        os.makedirs(traj_save_dir, exist_ok=True)
        # save result summary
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
        result_fpath = os.path.join(traj_save_dir, "result.json")
        with open(result_fpath, "w") as fwrite:
            json.dump(result, fwrite, indent=4)
        
        # save trajectory
        traj_fpath = os.path.join(traj_save_dir, "trajectory.pkl")
        with open(traj_fpath, "wb") as fwrite:
            pickle.dump(traj, fwrite)
        
        # render trajectory to html
        html_fpath = os.path.join(traj_save_dir, "trajectory.html")
        render_single_trajectory_to_html(traj, html_fpath)
        
        _total_success += 1 if success else 0
        _total_errors += 1 if error else 0
    print((
        f"Success rate: {_total_success}/{len(all_trajectories)} "
        f"Error rate: {_total_errors}/{len(all_trajectories)} "
        f"Saved {len(all_trajectories)} trajectories to {base_save_dir}"
    ))
    overall_result = {
        'success_rate': _total_success/len(all_trajectories),
        'error_rate': _total_errors/len(all_trajectories),
        'n_trajectories': len(all_trajectories),
        'total_time (m)': _total_time / 60.0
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
    n_repeats: Annotated[int, typer.Option(help="Number of times to repeat the full rollout process.")] = 3,
    n_parallel: Annotated[int, typer.Option(help="Number of parallel rollouts to execute at once.")] = 128,
    n_samples: Annotated[Optional[int], typer.Option(help="Number of task samples to rollout. If not set, roll out all tasks in the base directory.")] = None,
    per_task_timeout: Annotated[Optional[float], typer.Option(help="Timeout for each task rollout.")] = None,
    use_vllm_proxy: Annotated[bool, typer.Option(help="Whether to use the pipeline with vLLM proxy. If False, will directly use AsyncOpenAIAPIEngine for rollouts.")] = False,
    vllm_proxy_port: Annotated[int, typer.Option(help="Port number for the vLLM proxy server. Only used if use_vllm_proxy is True.")] = 12690
):
    proxy_server_ip, proxy_server_port = None, None
    if use_vllm_proxy:
        # proxy_server_ip, proxy_server_port, proxy_log_fpath = "0.0.0.0", vllm_proxy_port, None # debugging
        proxy_server_ip, proxy_server_port, proxy_log_fpath = run_vllm_proxy_server_mp("0.0.0.0", vllm_proxy_port)
        print(f"started vLLM proxy server, logs at {proxy_log_fpath}")

    val_dset = load_val_dataset(dset_fpath)
    print(f'=== Starting rollout loop with {dset_fpath} ===')
    for repeat_idx in range(n_repeats):
        print(f"=== Starting rollout repeat {repeat_idx+1}/{n_repeats} ===")
        trajectories = full_rollout(
            val_dset,
            llm_base_url=llm_base_url,
            llm_model_id=llm_model_id,
            llm_api_key=llm_api_key,
            max_input_tokens=max_input_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            agent_max_history=agent_max_history,
            agent_hist_use_actionable_text=agent_hist_use_actionable_text,
            base_save_dir=os.path.join(base_save_dir, f"repeat_{repeat_idx}"),
            n_parallel=n_parallel,
            n_samples=n_samples,
            per_task_timeout=per_task_timeout,
            use_vllm_proxy=use_vllm_proxy,
            proxy_server_ip=proxy_server_ip,
            proxy_server_port=proxy_server_port
        )
    return


if __name__ == "__main__":
    app()