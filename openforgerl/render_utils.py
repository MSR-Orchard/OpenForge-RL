import json
import base64
import io
import numpy as np
import re
import wandb
import os
import html
import pickle
from openai.types.chat.chat_completion import ChatCompletion
from typing import Optional
from copy import deepcopy
from PIL import Image, ImageDraw, ImageFont, ImageColor

from openforgerl.rollout_core import Trajectory


def compact(d, indent=0):
    def tight(obj):
        return json.dumps(obj, separators=(',', ':'))
    
    out_str = ''
    for i, (k, v) in enumerate(d.items()):
        comma = ',' if i < len(d) else ''
        out_str += f'{" " * indent}{tight(k)}:{tight(v)}{comma}\n'
    return out_str


def image_array_to_base64(image_array, resize_factor = None):
    image_pil = Image.fromarray(image_array)
    if resize_factor is not None:
        ori_size = image_pil.size
        new_size = (int(ori_size[0] * resize_factor), int(ori_size[1] * resize_factor))
        image_pil = image_pil.resize(new_size)
    image_bytes = io.BytesIO()
    image_pil.save(image_bytes, format='PNG')
    image_bytes.seek(0)
    return base64.b64encode(image_bytes.getvalue()).decode('utf-8')


def _process_html_friendly_text(text: str):
    return html.escape(text)


def _get_trajectory_reward(trajectory: Trajectory):
    total_reward = 0
    terminal_reward = 0
    for turn in trajectory.data:
        if 'reward' in turn.keys():
            reward = turn['reward']
            total_reward += reward
            terminal_reward = reward
            if turn.get('done', False):
                break
    return total_reward, terminal_reward


def draw_point(image: Image.Image, point: list, color=None):
    if isinstance(color, str):
        try:
            color = ImageColor.getrgb(color)
            color = color + (128,)
        except ValueError:
            color = (255, 0, 0, 128)
    else:
        color = (255, 0, 0, 128)
 
    overlay = Image.new('RGBA', image.size, (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    radius = min(image.size) * 0.05
    x, y = point

    overlay_draw.ellipse(
        [(x - radius, y - radius), (x + radius, y + radius)],
        fill=color  # Red with 50% opacity
    )

    image = image.convert('RGBA')
    combined = Image.alpha_composite(image, overlay)

    return combined.convert('RGB')


def _render_resp_from_engine_output(engine_output: dict | ChatCompletion):
    if isinstance(engine_output, ChatCompletion):
        engine_output = engine_output.model_dump()

    output_messages = engine_output['choices'][0]['message']
    tools = output_messages.get('tool_calls', [])
    reasoning_content = output_messages.get('reasoning_content', None) or output_messages.get('reasoning', None)

    resp_w_reasoning = output_messages['content'] or ''
    if reasoning_content:
        cleaned_reasoning = reasoning_content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
        resp_w_reasoning = f"<think>\n{cleaned_reasoning}\n</think>{resp_w_reasoning}"

    if tools:
        text_action = (
            f"{resp_w_reasoning}\n"
            f"<tool_calls>\n{json.dumps(tools)}</tool_calls>\n\n"
        )
    else:
        text_action = resp_w_reasoning
    return text_action


def render_single_trajectory_to_html(trajectory: Trajectory, output_fpath: str):
    config_text = compact(
        {
            "make_config": trajectory.make_config,
            "reset_config": trajectory.reset_config,
            "meta_reward_config": trajectory.meta_reward_config
        },
        indent=4
    )
    content = f"<pre><em>Env config:</em>{config_text}</pre>"
    total_reward, terminal_reward = _get_trajectory_reward(trajectory)
    content += f"<pre><em>Total reward:</em>{total_reward:.2f}</pre>"
    content += f"<pre><em>Terminal reward:</em>{terminal_reward:.2f}</pre>"
    content += f"<pre><em>len(traj.io_pairs):</em>{len(trajectory.io_pairs)}</pre>"
    content += f"<pre><em>Error (if any):</em>{trajectory.error}</pre>"
    timing_text = compact(trajectory.timing, indent=4)
    content += f"<pre><em>Timing:</em>{timing_text}</pre>"

    traj_len = 0
    is_done = False
    for idx, data in enumerate(trajectory.data):
        if "observation" in data.keys():
            # is observation
            obs = data["observation"]
            obs_text = ''
            obs_image = None
            if isinstance(obs, np.ndarray):
                obs_image = obs
            elif isinstance(obs, str):
                obs_text = obs
                obs_text = _process_html_friendly_text(obs_text)
            elif isinstance(obs, dict):
                assert 'img_obs' in obs.keys() and 'text_obs' in obs.keys(), f"Unsupported observation dict format: {obs}"
                obs_image = obs['img_obs']
                obs_text = obs['text_obs']
                obs_text = _process_html_friendly_text(obs_text)
            else:
                raise ValueError(f"Unsupported observation type: {type(obs)}")
            is_done = data.get('done', False)
            traj_len += 1 if not is_done else 0
            
            is_done_str = str(is_done)
            status_text = f"{is_done_str=}"
            if idx + 1 < len(trajectory.data):
                ### for GUI tasks, we also render the next action on the current obs
                next_data = trajectory.data[idx + 1]
                if '_parsed_action' in next_data.keys() and obs_image is not None:
                    parsed_action = next_data['_parsed_action']
                    ori_obs_image = deepcopy(obs_image)
                    try:
                        if isinstance(parsed_action, str):
                            parsed_action = json.loads(parsed_action)
                        if 'action_type' in parsed_action.keys() and parsed_action['action_type'] == 'click':
                            x = parsed_action.get('x', 0)
                            y = parsed_action.get('y', 0)
                            obs_image = draw_point(Image.fromarray(obs_image), [x, y], color='green')
                            obs_image = np.array(obs_image)
                    except Exception as e:
                        print(f"Error drawing point: {e}")
                        obs_image = ori_obs_image
            if obs_image is None:
                content += (
                    '<div class="obs">'
                        f"<h4>Observation: {status_text}</h4>"
                        f'<pre>{obs_text}</pre>'
                    '</div>'
                ) 
            else:
                # for image smaller than 500x500, we don't resize;
                # for larger images, we resize to half for better visualization in HTML
                resize_factor = None
                if obs_image.shape[0] > 500 or obs_image.shape[1] > 500:
                    resize_factor = 0.5
                image_b64 = image_array_to_base64(obs_image, resize_factor=resize_factor)
                content += (
                    '<div class="obs">'
                        f"<h4>Observation: {status_text}</h4>"
                        f'<pre>{obs_text}</pre>'
                        f'<img src="data:image/png;base64,{image_b64}"/>'
                    '</div>'
                )
        else:
            # is action
            other_metadata = {}
            if "actionable_text" in data:
                other_metadata["actionable_text"] = data["actionable_text"]
            if "_parsed_action" in data:
                other_metadata["_parsed_action"] = data["_parsed_action"]
            if "turn_reward" in data:
                other_metadata["turn_reward"] = data["turn_reward"]
            if len(other_metadata) > 0:
                other_metadata_str = compact(other_metadata, indent=4)
                content += f'<pre class="action_metadata"><em>Action Metadata:</em><br/>{other_metadata_str}</pre>'
            raw_action = _process_html_friendly_text(
                _render_resp_from_engine_output(data['engine_output'])
            )
            content += (
                '<div class="action">'
                    '<h4>Raw Action:</h4>'
                    f'<pre>{raw_action}</pre>'
                '</div>'
            )
    
    style = (
        ".action_metadata {background-color: grey;}\n"
        ".raw_action {background-color: grey;}\n"
        ".action {background-color: yellow;}\n"
        "pre {white-space: pre-wrap; word-wrap: break-word;}"
    )
    HTML_TEMPLATE = (
        "<html>\n"
        "<head>\n"
            "<meta charset=\"UTF-8\">\n"
            "<style>\n"
                f"{style}\n"
            "</style>\n"
        "</head>\n"
            "<body>\n"
                f"{content}\n"
            "</body>\n"
        "</html>\n"
    )
    with open(output_fpath, "w") as fwrite:
        fwrite.write(HTML_TEMPLATE)
    return HTML_TEMPLATE


def _render_single_trajectory_to_wandb(trajectory: Trajectory):
    config_text = compact(
        {
            "make_config": trajectory.make_config,
            "reset_config": trajectory.reset_config,
            "meta_reward_config": trajectory.meta_reward_config
        },
        indent=4
    )
    all_rewards = []
    for turn in trajectory.data:
        if 'reward' in turn:
            all_rewards.append(turn['reward'])
    total_reward = sum(all_rewards)
    terminal_reward = all_rewards[-1] if all_rewards else 0.0
    
    reward_text = compact({
        "total_reward": total_reward,
        "terminal_reward": terminal_reward,
        "len(traj.io_pairs)": len(trajectory.io_pairs),
        "timing": trajectory.timing,
        "error": trajectory.error,
    }, indent=4)
    row = [config_text, reward_text]
    for data in trajectory.data:
        if "observation" in data.keys():
            obs = data["observation"]
            done = data.get("done", False)
            obs_text = None
            obs_image = None
            if isinstance(obs, np.ndarray):
                pil_image = Image.fromarray(obs)
                obs_image = wandb.Image(pil_image)
            elif isinstance(obs, dict):
                assert 'img_obs' in obs.keys() and 'text_obs' in obs.keys(), f"Unsupported observation dict format: {obs}"
                if obs['img_obs'] is not None:
                    pil_image = Image.fromarray(obs['img_obs'])
                    obs_image = wandb.Image(pil_image)
                obs_text = obs['text_obs']
            elif isinstance(obs, str):
                obs_text = obs
            else:
                raise ValueError(f"Unsupported observation type: {type(obs)}")
            row.append(obs_text)
            row.append(obs_image)
            if done:
                break
        else:
            ## action, all strings/ints
            # row.append(data.get("action", "None"))
            row.append(_render_resp_from_engine_output(data['engine_output']))
    return row


def render_single_trajectory_to_wandb(
    wandb_run,
    trajectory: Trajectory,
    trajectory_idx: int,
    step_idx: int,
    max_traj_len: int,
    prefix: str = 'val',
    prev_table_to_combine: Optional[wandb.Table] = None,
):
    ### make a wandb table, where each row is a trajectory
    ## each trajectory is (config, r_T, s, a, s, a, ... s_T)
    columns = ["config", "reward"]
    for i in range(max_traj_len):
        columns.append(f"obs text {i}")
        columns.append(f"obs image {i}")
        columns.append(f"action {i}")
    # terminal observation
    columns.append(f"obs image {max_traj_len}")
    columns.append(f"obs text {max_traj_len}")

    row = _render_single_trajectory_to_wandb(trajectory)
    while len(row) < len(columns):
        row.append(None)
    if len(row) > len(columns):
        print(f"Warning: trajectory row has more elements ({len(row)}) than columns ({len(columns)})? Truncating the row.")
        row = row[:len(columns)]
    
    ### log to wandb 
    columns.insert(0, "step")
    row.insert(0, step_idx)
    
    if prev_table_to_combine is not None:
        new_table = wandb.Table(columns=columns, data=prev_table_to_combine.data)
        new_table.add_data(*row)
        table = new_table
    else:
        table = wandb.Table(data=[row], columns=columns)
    
    print(f"Logging {len(table.data)} trajectories with {columns=} to wandb at step {step_idx}")
    wandb_run.log({f"{prefix}/trajectory_{trajectory_idx}": table}, step=step_idx)
    return table


def save_raw_trajectories(trajectories: list[Trajectory], save_traj_dir: str, step_idx: int):
    assert save_traj_dir is not None, "save_traj_folder must be provided if save_trajectories is True"
    os.makedirs(save_traj_dir, exist_ok=True)
    trajs_pkl_file = os.path.join(save_traj_dir, f"val_trajs_step_{step_idx}.pkl")
    print(f"Saving {len(trajectories)} trajectories to {trajs_pkl_file}")
    with open(trajs_pkl_file, "wb") as fwrite:
        pickle.dump(trajectories, fwrite)
    print(f"Saved {len(trajectories)} trajectories to {trajs_pkl_file}")
    return trajs_pkl_file


def render_trajectories_to_wandb(
    wandb_run,
    trajectories: list[Trajectory],
    step_idx: int,
    prefix: str = 'val',
    max_traj_len: Optional[int] = None,
    prev_tables_to_combine: list[wandb.Table] = [],
):
    if max_traj_len is None:
        max_traj_len = max([traj.get_env_max_steps() for traj in trajectories])
    
    assert len(trajectories) == len(prev_tables_to_combine), \
        f"Length mismatch: {len(trajectories)} trajectories but {len(prev_tables_to_combine)=}"
    new_tables = []
    for i, traj in enumerate(trajectories):
        prev_table = prev_tables_to_combine[i]
        prev_table = render_single_trajectory_to_wandb(
            wandb_run=wandb_run,
            trajectory=traj,
            trajectory_idx=i,
            step_idx=step_idx,
            max_traj_len=max_traj_len,
            prefix=prefix,
            prev_table_to_combine=prev_table
        )
        new_tables.append(prev_table)
    return new_tables