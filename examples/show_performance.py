import os
import pickle
import typer
import json
import pandas as pd
import numpy as np
import typer
from tqdm import tqdm
from openai.types.chat.chat_completion import ChatCompletion
from typing import Annotated


app = typer.Typer()


def gather_info_from_folder(task_dir: str):
    result_file = os.path.join(task_dir, 'result.json')
    traj_file = os.path.join(task_dir, 'trajectory.pkl')
    with open(result_file, 'r') as fread:
        result_dict = json.load(fread)
    success = result_dict['success']
    error = result_dict['error']
    with open(traj_file, 'rb') as fread:
        traj = pickle.load(fread)
    all_prompt_tokens = []
    all_completion_tokens = []
    for turn in traj.io_pairs:
        engine_output = turn['engine_output']
        if isinstance(engine_output, ChatCompletion):
            ptoken = engine_output.usage.prompt_tokens
            ctoken = engine_output.usage.completion_tokens
        else:
            if 'usage' not in engine_output:
                print(f"Warning: 'usage' field not found in engine_output")
                ptoken = ctoken = None
            else:
                ptoken = engine_output['usage']['prompt_tokens']
                ctoken = engine_output['usage']['completion_tokens']
        
        if ptoken is not None:
            all_prompt_tokens.append(ptoken)
            all_completion_tokens.append(ctoken)
    n_turns = len(traj.io_pairs)
    total_time = sum(traj.timing.values())
    return {
        'success': success,
        'error': error,
        'n_turns': n_turns,
        'max_ptoken': max(all_prompt_tokens) if len(all_prompt_tokens) > 0 else 0,
        'max_ctoken': max(all_completion_tokens) if len(all_completion_tokens) > 0 else 0,
        'mean_ptoken': np.mean(all_prompt_tokens).item() if len(all_prompt_tokens) > 0 else 0,
        'mean_ctoken': np.mean(all_completion_tokens).item() if len(all_completion_tokens) > 0 else 0,
        'total_time': total_time,
        **traj.timing
    }


def gather_info(repeat_dir: str):
    task_dirs_to_gather = []
    for task_id in os.listdir(repeat_dir):
        task_dir = os.path.join(repeat_dir, task_id)
        result_file = os.path.join(task_dir, 'result.json')
        if not os.path.exists(result_file):
            continue
        task_dirs_to_gather.append(task_dir)

    data_rows = []
    repeat_base_name = os.path.basename(repeat_dir)
    for task_dir in tqdm(task_dirs_to_gather, desc=f"Gathering results from {repeat_base_name}"):
        task_id = os.path.basename(task_dir)
        info_dict = gather_info_from_folder(task_dir)
        info_dict['task_id'] = task_id
        data_rows.append(info_dict)
    return data_rows


def gather_pd(eval_dir: str, max_repeat: int):
    total_data_rows = []
    for repeat_id in os.listdir(eval_dir):
        if 'repeat_' not in repeat_id:
            continue
        repeat_idx = int(repeat_id.split('repeat_')[-1])
        if repeat_idx >= max_repeat:
            continue
        repeat_data = gather_info(os.path.join(eval_dir, repeat_id))
        for data_row in repeat_data:
            data_row['repeat_idx'] = repeat_idx
        total_data_rows.extend(repeat_data)
    df = pd.DataFrame(total_data_rows)
    return df


def show_performance(df: pd.DataFrame):
    mean_success = df['success'].mean()
    mean_error = df['error'].mean()
    mean_n_turns = df['n_turns'].mean()
    max_max_ptoken = df['max_ptoken'].max()
    mean_ctokens = df['mean_ctoken'].mean()
    max_total_time = df['total_time'].max()
    mean_total_time = df['total_time'].mean()
    n_repeats = df['repeat_idx'].nunique()
    n_tasks = df['task_id'].nunique()
    print(
        f"[[Performance Summary ({n_repeats} repeats)]]\n"
        f"{'pass_avg:':<18}{mean_success:>8.2%}\t"
        f"{'error_avg:':<18}{mean_error:>8.2%}\t"
        f"{'avg_turns:':<18}{mean_n_turns:>8.2f}\n"
        f"{'max_ptokens:':<18}{max_max_ptoken:>8}\t"
        f"{'avg_ctokens:':<18}{mean_ctokens:>8.2f}\n"
        f"{'max_total_time:':<18}{max_total_time:>7.2f}s\t"
        f"{'avg_total_time:':<18}{mean_total_time:>7.2f}s\n"
        f"{'n_tasks:':<18}{n_tasks:>8}"
    )
    ## best of n performance
    success = 0
    for task_id, group in df.groupby('task_id'):
        if group['success'].any():
            success += 1
    pass_at_k = success / df['task_id'].nunique()
    ## pass^k performance
    success = 0
    for task_id, group in df.groupby('task_id'):
        if group['success'].all():
            success += 1
    pass_power_k = success / df['task_id'].nunique()
    success_per_repaet = df.groupby('repeat_idx')['success'].mean()
    std_success_per_repeet = success_per_repaet.std()
    print((
        f"[[Best-of-n Performance]]\n"
        f"{'pass@1:':<18}{mean_success:>4.2%}pm{std_success_per_repeet:>4.2%}\t"
        f"{'pass@k:':<18}{pass_at_k:>8.2%}\t"
        f"{'pass^k:':<18}{pass_power_k:>8.2%}\t"
        f"{'n_repeats:':<18}{n_repeats:>8}"
    ))
    return


@app.command()
def main(
    eval_dir: Annotated[str, typer.Option(help="The directory of the evaluation results.")],
    max_repeat: Annotated[int, typer.Option(help="The maximum number of repeats to include in the analysis.")] = 100
):
    df = gather_pd(eval_dir, max_repeat)
    show_performance(df)
    return


if __name__ == "__main__":
    app()