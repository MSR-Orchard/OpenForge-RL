from openforgerl.rollout_core import (
    ReACTAgent,
    AsyncOpenAIAPIEngine,
    Trajectory,
    rollout_async,
    rollout_dummy_async,
    parse_env_config,
    PipelineEnvInstanceConfig
)
from openforgerl.proxy.vllm_proxy import vLLMEngineProxyClient
from openforgerl.llm_utils import _extract_images_and_convert_messages, _convert_list_content_to_text
from openforgerl.render_utils import render_trajectories_to_wandb, save_raw_trajectories

import numpy as np
import asyncio
import uuid
import torch
import os
import time
import gc
from PIL import Image
from openai.types.chat.chat_completion import ChatCompletion

from verl.utils import hf_processor, hf_tokenizer
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from tensordict import TensorDict


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0


def _estimate_engine_input_image_url_chars(engine_input) -> tuple[int, int]:
    n_urls = 0
    total_chars = 0
    if not isinstance(engine_input, dict):
        return n_urls, total_chars
    for msg in engine_input.get("messages", []):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image_url":
                continue
            image_url = item.get("image_url", {})
            url = image_url.get("url") if isinstance(image_url, dict) else None
            if isinstance(url, str):
                n_urls += 1
                total_chars += len(url)
    return n_urls, total_chars


def _estimate_multi_modal_tensor_bytes(multi_modal_inputs_list) -> tuple[int, int, dict[str, int]]:
    n_mm_samples = 0
    total_bytes = 0
    bytes_by_key = {}
    for mm_inputs in multi_modal_inputs_list:
        if not mm_inputs:
            continue
        n_mm_samples += 1
        for key, value in mm_inputs.items():
            if torch.is_tensor(value):
                n_bytes = value.numel() * value.element_size()
                total_bytes += n_bytes
                bytes_by_key[key] = bytes_by_key.get(key, 0) + n_bytes
    return n_mm_samples, total_bytes, bytes_by_key


def _summarize_multi_modal_tensor_dtypes(multi_modal_inputs_list) -> dict[str, set[str]]:
    dtypes_by_key = {}
    for mm_inputs in multi_modal_inputs_list:
        if not mm_inputs:
            continue
        for key, value in mm_inputs.items():
            if torch.is_tensor(value):
                dtypes_by_key.setdefault(key, set()).add(str(value.dtype))
    return dtypes_by_key


def _compact_multi_modal_tensor_storage(multi_modal_inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    dtype_name = os.getenv("OPFORGE_VLM_PIXEL_VALUES_DTYPE", "").strip().lower()
    if dtype_name in ("", "none", "fp32", "float32"):
        return multi_modal_inputs
    if dtype_name not in ("bf16", "bfloat16"):
        raise ValueError(
            "OPFORGE_VLM_PIXEL_VALUES_DTYPE must be one of: '', none, fp32, float32, bf16, bfloat16"
        )

    for key in ("pixel_values", "pixel_values_videos"):
        value = multi_modal_inputs.get(key)
        if torch.is_tensor(value) and value.is_floating_point() and value.dtype != torch.bfloat16:
            multi_modal_inputs[key] = value.to(dtype=torch.bfloat16)
    return multi_modal_inputs


def _process_vision_info(processor, messages) -> dict[str, torch.Tensor]:
    """Process vision information in the messages."""
    multi_modal_data = {}
    if processor is not None:
        from qwen_vl_utils import process_vision_info
        images, videos = process_vision_info(
            messages, image_patch_size=processor.image_processor.patch_size, return_video_metadata=True
        )
        if images is not None:
            multi_modal_data["images"] = images
        if videos is not None:
            multi_modal_data["videos"] = videos
    return multi_modal_data


def _apply_chat_template(
    processor,
    tokenizer,
    messages: list[dict],
    tools: list[dict] = None,
    images: list[Image.Image] = None,
    videos: list[tuple[torch.Tensor, dict]] = None,
    apply_chat_template_kwargs: dict = {}
):
    """Apply chat template to messages with optional tools, images, and videos.

    Args:
        messages (list[dict]): Input messages.
        tools (list[dict], optional): Tools schemas. Defaults to None.
        images (list[Image.Image], optional): Input images. Defaults to None.
        videos (list[tuple[torch.Tensor, dict]], optional): Input videos. Defaults to None.
        remove_system_prompt (bool, optional): Whether to remove system prompt. Defaults to False.

    Returns:
        list[int]: Prompt token ids.
    """
    if not apply_chat_template_kwargs:
        apply_chat_template_kwargs = {
            "add_generation_prompt": True,
        }

    if processor is not None:
        raw_prompt = processor.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            **apply_chat_template_kwargs,
        )

        # split the videos and according metadatas
        if videos is not None:
            videos, video_metadatas = zip(*videos, strict=False)
            videos, video_metadatas = list(videos), list(video_metadatas)
        else:
            video_metadatas = None

        model_inputs = processor(
            text=[raw_prompt],
            images=images,
            videos=videos,
            video_metadatas=video_metadatas,
            return_tensors="pt",
            do_sample_frames=False,
        )
        prompt_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
    else:
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            **apply_chat_template_kwargs,
        )
    return prompt_ids


def _compute_multi_modal_inputs(
    processor, tokenizer, input_ids, images = None, videos = None
) -> dict[str, torch.Tensor]:
    """Compute multi-modal inputs with image and video."""
    multi_modal_inputs = {}
    if processor is None:
        return multi_modal_inputs

    # split the videos and according metadatas
    if videos is not None:
        videos, video_metadatas = zip(*videos, strict=False)
        videos, video_metadatas = list(videos), list(video_metadatas)
    else:
        video_metadatas = None
    current_text = tokenizer.decode(input_ids.squeeze(0), skip_special_tokens=True)
    multi_modal_inputs = processor(
        text=[current_text],
        images=images,
        videos=videos,
        video_metadatas=video_metadatas,
        return_tensors="pt",
        do_sample_frames=False,
    )
    multi_modal_inputs.pop("input_ids", None)
    multi_modal_inputs.pop("attention_mask", None)

    # We must use dict(multi_modal_inputs) to convert BatchFeature values to a new dict
    # because np.array() only keeps the keys for BatchFeature.
    multi_modal_inputs = dict(multi_modal_inputs.convert_to_tensors("pt"))
    multi_modal_inputs = _compact_multi_modal_tensor_storage(multi_modal_inputs)
    return multi_modal_inputs


def _compute_position_ids(processor, input_ids, attention_mask, multi_modal_inputs) -> torch.Tensor:
    """Compute position ids for multi-modal inputs."""
    if processor is None:
        return compute_position_id_with_mask(attention_mask)  # (1, seq_len)

    image_grid_thw = multi_modal_inputs.get("image_grid_thw")
    video_grid_thw = multi_modal_inputs.get("video_grid_thw")

    # Model's get_rope_index has been dynamically bind to the processor.
    vision_position_ids, _ = processor.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    vision_position_ids = vision_position_ids.transpose(0, 1)  # (3, 1, seq_len) => (1, 3, seq_len)

    valid_mask = attention_mask[0].bool()
    text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
    text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
    text_position_ids = text_position_ids.unsqueeze(0)
    position_ids = torch.cat((text_position_ids, vision_position_ids), dim=1)  # (1, 4, seq_length)
    return position_ids


_QWEN_VISION_SPECIAL_REPLACEMENTS = {
    "<|vision_start|>": "[vision_start]",
    "<|vision_end|>": "[vision_end]",
    "<|image_pad|>": "[image_pad]",
    "<|video_pad|>": "[video_pad]",
}


def _sanitize_qwen_vision_specials(obj):
    """Prevent generated text from being reinterpreted as real vision placeholders."""
    if isinstance(obj, str):
        for src, dst in _QWEN_VISION_SPECIAL_REPLACEMENTS.items():
            obj = obj.replace(src, dst)
        return obj
    if isinstance(obj, list):
        return [_sanitize_qwen_vision_specials(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_qwen_vision_specials(item) for item in obj)
    if isinstance(obj, dict):
        return {key: _sanitize_qwen_vision_specials(value) for key, value in obj.items()}
    if hasattr(obj, "model_dump"):
        return _sanitize_qwen_vision_specials(obj.model_dump())
    return obj


def _tokenize_single_io_pair(sample, processor, tokenizer, max_prompt_length, max_response_length):
    """
    Tokenize a single io_pair into padded tensors following verl conventions:
    - prompt: left-padded to max_prompt_length
    - response: right-padded to max_response_length
    - response_mask: 1 for LLM-generated tokens, 0 for padding
    """
    is_multi_modal = processor is not None
    contain_multi_part_contents = False
    for msg in sample["engine_input"]['messages']:
        if isinstance(msg['content'], list):
            contain_multi_part_contents = True
            break
    hf_messages, tools, images = _extract_images_and_convert_messages(
        sample["engine_input"],
        content_format="list" if is_multi_modal or contain_multi_part_contents else "string"
    )
    if contain_multi_part_contents and not is_multi_modal:
        print(f"[WARNING] Found multi-part content in messages but {is_multi_modal=}. Need to convert to string.")
        for msg in hf_messages:
            if isinstance(msg['content'], list):
                msg['content'] = _convert_list_content_to_text(msg['content'])
    hf_messages = _sanitize_qwen_vision_specials(hf_messages)

    multi_modal_data = _process_vision_info(processor, hf_messages)
    images = multi_modal_data.get("images")
    videos = multi_modal_data.get("videos")

    # Aapply chat template and tokenize
    raw_prompt_ids = _apply_chat_template(
        processor,
        tokenizer,
        hf_messages,
        tools=tools,
        images=images,
        videos=videos,
        apply_chat_template_kwargs={"add_generation_prompt": True}
    )

    ## this DOES NOT work if response contains tool calls
    # raw_response_ids = tokenizer.encode(sample["text_output"], add_special_tokens=False)
    # raw_response_ids.append(tokenizer.eos_token_id)
    ## this works
    if isinstance(sample['engine_output'], ChatCompletion):
        text_output = sample['engine_output'].choices[0].message.content
        reasoning_content = sample['engine_output'].choices[0].message.reasoning_content
        tool_calls = sample['engine_output'].choices[0].message.tool_calls
    else:
        text_output = sample['engine_output']['choices'][0]['message']['content']
        reasoning_content = sample['engine_output']['choices'][0]['message'].get('reasoning_content', None)
        tool_calls = sample['engine_output']['choices'][0]['message'].get('tool_calls', [])
    text_output = text_output or '' # reasoning models might have empty text_output. If so, make it ''
    text_output = _sanitize_qwen_vision_specials(text_output)
    reasoning_content = _sanitize_qwen_vision_specials(reasoning_content)
    tool_calls = _sanitize_qwen_vision_specials(tool_calls)
    
    hf_messages_w_response = hf_messages + [{
        "role": "assistant",
        "content": [
            {"type": "text", "text": text_output}
        ] if is_multi_modal else text_output,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls,
    }]
    full_prompt_ids = _apply_chat_template(
        processor,
        tokenizer,
        hf_messages_w_response,
        tools=tools,
        images=images,
        videos=videos,
        apply_chat_template_kwargs={
            "add_generation_prompt": False  # since the response is already included, we should NOT add generation prompt
        },
    )
    raw_response_ids = full_prompt_ids[len(raw_prompt_ids):]


    # Truncate if needed
    if len(raw_prompt_ids) > max_prompt_length:
        raw_prompt_ids = raw_prompt_ids[-max_prompt_length:]
        # SAFETY NET (image/placeholder reconciliation after left-truncation).
        # Left-truncation keeps the TAIL of the prompt, which can drop earlier
        # <|vision_start|><|image_pad|>...<|vision_end|> blocks. But `images` below
        # still feeds ALL images to _compute_multi_modal_inputs, so pixel_values /
        # image_grid_thw describe more images than the truncated input_ids has
        # placeholders for. The megatron forward then scatters N images' vision
        # embeds into fewer/zero placeholder slots and crashes:
        #   "shape mismatch: value tensor of shape [1824,4096] cannot be broadcast
        #    to indexing result of shape [0,4096]".
        # Fix: keep only the images whose placeholder block fully survived the cut,
        # so pixel_values stays consistent with input_ids. Dropped images are the
        # OLDEST (truncation keeps the most recent screenshots).
        if is_multi_modal and images:
            vstart_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
            vend_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ipad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            # If the cut landed INSIDE an image block, the kept prefix begins with
            # that block's leftover image_pad/vision_end (its opening vision_start was
            # cut). Drop that partial fragment so every surviving block is whole.
            cut = 0
            while cut < len(raw_prompt_ids) and raw_prompt_ids[cut] in (ipad_id, vend_id):
                cut += 1
            if cut:
                raw_prompt_ids = raw_prompt_ids[cut:]
            n_keep = raw_prompt_ids.count(vstart_id)  # exactly one vision_start per image
            if n_keep < len(images):
                print(
                    f"[_tokenize_single_io_pair] prompt truncated to {max_prompt_length} "
                    f"tokens: {n_keep}/{len(images)} image block(s) survived; dropping "
                    f"{len(images) - n_keep} oldest image(s) to keep pixel_values aligned "
                    f"with input_ids",
                    flush=True,
                )
                images = images[-n_keep:] if n_keep > 0 else None
    if len(raw_response_ids) > max_response_length:
        raw_response_ids = raw_response_ids[:max_response_length]

    # Left-pad prompt
    tokenizer.padding_side = "left"
    prompt_output = tokenizer.pad(
        {"input_ids": [raw_prompt_ids]},
        padding="max_length",
        max_length=max_prompt_length,
        return_tensors="pt",
        return_attention_mask=True,
    )
    if prompt_output["input_ids"].dim() == 1:
        prompt_output["input_ids"] = prompt_output["input_ids"].unsqueeze(0)
        prompt_output["attention_mask"] = prompt_output["attention_mask"].unsqueeze(0)

    # Right-pad response
    tokenizer.padding_side = "right"
    response_output = tokenizer.pad(
        {"input_ids": [raw_response_ids]},
        padding="max_length",
        max_length=max_response_length,
        return_tensors="pt",
        return_attention_mask=True,
    )
    if response_output["input_ids"].dim() == 1:
        response_output["input_ids"] = response_output["input_ids"].unsqueeze(0)
        response_output["attention_mask"] = response_output["attention_mask"].unsqueeze(0)

    # Response mask: all 1s for LLM tokens, 0 for padding
    raw_response_mask = [1] * len(raw_response_ids)
    response_mask_padded = tokenizer.pad(
        {"input_ids": [raw_response_mask]},
        padding="max_length",
        max_length=max_response_length,
        return_tensors="pt",
        return_attention_mask=False,
    )
    if response_mask_padded["input_ids"].dim() == 1:
        response_mask_padded["input_ids"] = response_mask_padded["input_ids"].unsqueeze(0)
    response_mask = response_mask_padded["input_ids"] * response_output["attention_mask"]

    # Concatenate prompt + response
    attn_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
    input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)

    # Multi-modal inputs (pixel_values, image_grid_thw, etc.)
    mm_inputs = {}
    if processor is not None and images:
        mm_inputs = _compute_multi_modal_inputs(
            processor, tokenizer,
            input_ids,
            images=images,
            videos=videos
        )

    # Position IDs
    pos_ids = _compute_position_ids(processor, input_ids, attn_mask, mm_inputs)
    return {
        "prompt_ids": prompt_output["input_ids"],
        "response_ids": response_output["input_ids"],
        "response_mask": response_mask,
        "attention_mask": attn_mask,
        "input_ids": input_ids,
        "position_ids": pos_ids,
        "multi_modal_inputs": mm_inputs if mm_inputs else None,
    }


def verl_post_process(
    trajectories: list[Trajectory],
    verl_gen_batch,
    verl_config,
    is_validate=False,
):
    """
    Convert trajectories into a DataProto batch for verl training.
    See: third_party/verl/verl/experimental/agent_loop/agent_loop.py (_postprocess, _agent_loop_postprocess)

    Each trajectory's terminal reward is propagated to all turns.
    Each turn (io_pair) becomes an independent training sample.
    uid = trajectory.gid ensures GRPO grouping works correctly.

    NOTE: The output batch size may differ from the input batch size (one sample
    per turn, not per trajectory). The caller (ray_trainer.py) needs to use this
    output directly instead of doing batch.repeat().union(gen_batch_output).

    Returns:
        DataProto with: (bsz is actually dynamic in this case)
        - prompts: [bsz, prompt_length]
        - responses: [bsz, response_length]
        - response_mask: [bsz, response_length], 1 for LLM tokens, 0 for padding
        - input_ids: [bsz, prompt_length + response_length]
        - attention_mask: [bsz, prompt_length + response_length]
        - position_ids: [bsz, 4, seq_len] for VLM or [bsz, seq_len] for text-only
        - rm_scores: [bsz, response_length], reward placed at last valid token
        - non_tensor_batch["uid"]: group id for GRPO advantage normalization
        - non_tensor_batch["multi_modal_inputs"]: vision features (if applicable)
    """
    model_local_path = verl_config.actor_rollout_ref.model.path
    tokenizer = hf_tokenizer(model_local_path, trust_remote_code=True)
    processor = hf_processor(model_local_path, trust_remote_code=True)

    max_prompt_length = verl_config.data.max_prompt_length
    max_response_length = verl_config.data.max_response_length
    keep_trajectories = is_validate or os.getenv("OPFORGE_SAVE_TRAIN_TRAJ", "0") == "1"
    drop_raw_trajectory_payloads = not keep_trajectories
    print(
        "[MEM] verl_post_process "
        f"is_validate={is_validate} keep_trajectories={keep_trajectories} "
        f"drop_raw_trajectory_payloads={drop_raw_trajectory_payloads} "
        f"max_prompt_length={max_prompt_length} max_response_length={max_response_length}",
        flush=True,
    )

    # Step 1: Collect all io_pairs, propagate terminal reward to all turns
    all_samples = []
    for traj in trajectories:
        if len(traj.io_pairs) == 0:
            continue
        total_reward = np.sum([io_pair["reward"] for io_pair in traj.io_pairs])
        num_turns = len(traj.io_pairs)
        for io_pair in traj.io_pairs:
            turn_reward = io_pair.get("turn_reward", 0.0)
            sample = {
                "engine_input": io_pair["engine_input"],
                "text_output": io_pair["text_output"],
                "engine_output": io_pair["engine_output"],
                "reward": total_reward + turn_reward,  # if there are turn-level rewards/penalties, add them
                "uid": io_pair["_gid"],
                "tid": io_pair["_tid"],
                "num_turns": num_turns,
            }
            if drop_raw_trajectory_payloads:
                sample["_io_pair_ref"] = io_pair
            all_samples.append(sample)

    if len(all_samples) == 0:
        raise ValueError("No io_pairs found in trajectories")
    raw_image_url_count = 0
    raw_image_url_chars = 0
    if drop_raw_trajectory_payloads:
        for sample in all_samples:
            n_urls, n_chars = _estimate_engine_input_image_url_chars(sample["engine_input"])
            raw_image_url_count += n_urls
            raw_image_url_chars += n_chars
    print(
        "[MEM] verl_post_process collected "
        f"trajectories={len(trajectories)} samples={len(all_samples)} "
        f"raw_image_urls={raw_image_url_count} "
        f"raw_image_url_chars={raw_image_url_chars} "
        f"approx_raw_image_url_size={_format_bytes(raw_image_url_chars)}",
        flush=True,
    )

    # Step 2: Tokenize each sample
    tokenized = []
    uids = []
    tids = [] # for debugging
    rewards = []
    num_turns_list = []
    cleared_engine_inputs = 0
    for sample in all_samples:
        tok = _tokenize_single_io_pair(
            sample, processor, tokenizer, max_prompt_length, max_response_length
        )
        tokenized.append(tok)
        uids.append(sample["uid"])
        tids.append(sample["tid"])
        rewards.append(sample["reward"])
        num_turns_list.append(sample["num_turns"])
        if drop_raw_trajectory_payloads:
            source_io_pair = sample.pop("_io_pair_ref", None)
            sample["engine_input"] = None
            if source_io_pair is not None:
                if source_io_pair.get("engine_input") is not None:
                    cleared_engine_inputs += 1
                source_io_pair["engine_input"] = None
    if drop_raw_trajectory_payloads:
        print(
            "[MEM] verl_post_process cleared raw engine_input refs "
            f"cleared={cleared_engine_inputs}/{len(all_samples)}",
            flush=True,
        )
        collected = gc.collect()
        print(
            "[MEM] verl_post_process gc after raw payload drop "
            f"collected={collected}",
            flush=True,
        )

    # Step 3: Stack into batch tensors
    bsz = len(tokenized)
    prompt_ids = torch.cat([t["prompt_ids"] for t in tokenized], dim=0)
    response_ids = torch.cat([t["response_ids"] for t in tokenized], dim=0)
    response_mask = torch.cat([t["response_mask"] for t in tokenized], dim=0)
    attention_mask = torch.cat([t["attention_mask"] for t in tokenized], dim=0)
    input_ids = torch.cat([t["input_ids"] for t in tokenized], dim=0)
    position_ids = torch.cat([t["position_ids"] for t in tokenized], dim=0)

    # Place reward at the last valid response token position
    prompt_length = prompt_ids.size(1)
    response_valid_lengths = attention_mask[:, prompt_length:].sum(dim=1) - 1
    rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
    rm_scores[torch.arange(bsz), response_valid_lengths.long()] = torch.tensor(
        rewards, dtype=torch.float32
    )

    batch = TensorDict(
        {
            "prompts": prompt_ids,
            "responses": response_ids,
            "response_mask": response_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "rm_scores": rm_scores,
        },
        batch_size=bsz,
    )

    non_tensor_batch = {
        "uid": np.array(uids, dtype=object),
        "tid": np.array(tids, dtype=object), # for debugging
        "__num_turns__": np.array(num_turns_list, dtype=np.int32),
    }
    multi_modal_inputs_list = [t["multi_modal_inputs"] for t in tokenized]
    if any(mm is not None for mm in multi_modal_inputs_list):
        non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs_list, dtype=object)
    n_mm_samples, mm_tensor_bytes, mm_bytes_by_key = _estimate_multi_modal_tensor_bytes(multi_modal_inputs_list)
    mm_by_key_text = ", ".join(
        f"{key}={_format_bytes(value)}" for key, value in sorted(mm_bytes_by_key.items())
    ) or "none"
    mm_dtypes_by_key = _summarize_multi_modal_tensor_dtypes(multi_modal_inputs_list)
    mm_dtype_text = ", ".join(
        f"{key}={','.join(sorted(value))}" for key, value in sorted(mm_dtypes_by_key.items())
    ) or "none"
    tensor_batch_bytes = sum(
        value.numel() * value.element_size()
        for value in batch.values()
        if torch.is_tensor(value)
    )
    print(
        "[MEM] verl_post_process built DataProto "
        f"bsz={bsz} tensor_batch_size={_format_bytes(tensor_batch_bytes)} "
        f"multi_modal_samples={n_mm_samples} "
        f"multi_modal_tensor_size={_format_bytes(mm_tensor_bytes)} "
        f"multi_modal_by_key=({mm_by_key_text}) "
        f"multi_modal_dtypes=({mm_dtype_text})",
        flush=True,
    )

    out = DataProto(batch=batch, non_tensor_batch=non_tensor_batch)

    # Aggregate timing from all trajectories
    total_timing = {}
    for traj in trajectories:
        for k, v in traj.timing.items():
            total_timing[k] = total_timing.get(k, 0) + v
    out.meta_info["timing"] = total_timing

    # Compute episode-level metrics
    episode_lens = [len(traj.io_pairs) for traj in trajectories if traj.io_pairs]
    terminal_rewards = [traj.io_pairs[-1]["reward"] for traj in trajectories if traj.io_pairs]
    ### assumes one data source
    _data_source = verl_gen_batch.non_tensor_batch["data_source"][0]
    _mean_len = float(np.mean(episode_lens)) if episode_lens else 0.0
    _mean_return = float(np.mean(terminal_rewards)) if terminal_rewards else 0.0
    _mean_success = float(np.mean([r > 0 for r in terminal_rewards])) if terminal_rewards else 0.0
    # tc stats
    _n_valid_tool_calls = 0
    _n_qwen_tctag_in_content = 0
    for sample in all_samples:
        engine_output = sample["engine_output"]
        if isinstance(engine_output, ChatCompletion):
            tool_calls = engine_output.choices[0].message.tool_calls or []
            content = engine_output.choices[0].message.content or ""
        else:
            tool_calls = engine_output['choices'][0]['message'].get('tool_calls', [])
            content = engine_output['choices'][0]['message']['content'] or ""
        _n_valid_tool_calls += len(tool_calls)
        if '<tool_call>' in content or '</tool_call>' in content:
            _n_qwen_tctag_in_content += 1
    _avg_valid_tc = _n_valid_tool_calls / len(all_samples) if all_samples else 0.0
    _avg_qwen_tctag_in_content = _n_qwen_tctag_in_content / len(all_samples) if all_samples else 0.0
    # other advanced stats
    _n_correct = sum(1 for r in terminal_rewards if r > 0)
    _n_incorrect = sum(1 for r in terminal_rewards if r <= 0)
    _all_correct_len = [l for l, r in zip(episode_lens, terminal_rewards) if r > 0]
    _all_incorrect_len = [l for l, r in zip(episode_lens, terminal_rewards) if r <= 0]
    _mean_correct_len = float(np.mean(_all_correct_len)) if _all_correct_len else 0.0
    _mean_incorrect_len = float(np.mean(_all_incorrect_len)) if _all_incorrect_len else 0.0
    _traj_gids = [traj.gid for traj in trajectories if traj.io_pairs]
    _all_cvinc_len_per_group = {}
    for l, r, gid in zip(episode_lens, terminal_rewards, _traj_gids):
        if gid not in _all_cvinc_len_per_group:
            _all_cvinc_len_per_group[gid] = {"correct": [], "incorrect": []}
        if r > 0:
            _all_cvinc_len_per_group[gid]["correct"].append(l)
        else:
            _all_cvinc_len_per_group[gid]["incorrect"].append(l)
    _mean_cvinc_len_per_group = []
    for gid, len_stats in _all_cvinc_len_per_group.items():
        if len(len_stats["correct"]) > 0 and len(len_stats["incorrect"]) > 0:
            mcl = np.mean(len_stats["correct"])
            micl = np.mean(len_stats["incorrect"])
            if mcl > 0:
                _mean_cvinc_len_per_group.append(micl / mcl)
    _mean_cvinc_len_ratio = 0.0 if not _mean_cvinc_len_per_group else float(np.mean(_mean_cvinc_len_per_group))
        
    if is_validate:
        out.meta_info["metrics"] = {
            f"val-core/{_data_source}/episode/len": _mean_len,
            f"val-core/{_data_source}/episode/return": _mean_return,
            f"val-core/{_data_source}/episode/success": _mean_success,
        }
    else:
        out.meta_info["metrics"] = {
            f"training/{_data_source}/episode/len": _mean_len,
            f"training/{_data_source}/episode/return": _mean_return,
            f"training/{_data_source}/episode/success": _mean_success,
            f"training/{_data_source}/episode/n_correct": _n_correct,
            f"training/{_data_source}/episode/n_incorrect": _n_incorrect,
            f"training/{_data_source}/episode/mean_correct_len": _mean_correct_len,
            f"training/{_data_source}/episode/mean_incorrect_len": _mean_incorrect_len,
            f"training/{_data_source}/episode/mean_cvinc_len_ratio": _mean_cvinc_len_ratio,
            f"training/{_data_source}/episode/mean_valid_tc": _avg_valid_tc,
            f"training/{_data_source}/episode/mean_qwen_tctag_in_content": _avg_qwen_tctag_in_content,
        }
    print(f"[DEBUG] current batch metrics = {out.meta_info['metrics']}")

    # Propagate data_source from input batch so validation metrics don't show "unknown"
    if "data_source" in verl_gen_batch.non_tensor_batch and "data_source" not in out.non_tensor_batch:
        out.non_tensor_batch["data_source"] = np.array([_data_source] * len(out.batch), dtype=object)
    # For validation: assign unique UIDs so metrics report @1 instead of variable @N
    # (multi-turn creates inconsistent group sizes; for training, shared UIDs are needed for GRPO)
    if is_validate:
        out.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(out.batch))], dtype=object
        )
    return out


def _react_agent_from_env(default_max_history: int) -> ReACTAgent:
    """Construct the rollout ReACTAgent, letting OPFORGE_AGENT_* env vars override
    its config so a training run can match its inference-time agent settings.

    Every default here reproduces the prior hardcoded behavior when the env vars
    are unset, so terminal_bench / osworld / claw_eval runs are byte-identical.
    The onlinem2w-molmo kimi-SFT training run opts in via
    OPFORGE_AGENT_MAX_HISTORY=3, OPFORGE_AGENT_USE_THINKING_MODEL=true,
    OPFORGE_AGENT_HIST_USE_ACTIONABLE_TEXT=true, OPFORGE_AGENT_ENV_STEP_FEEDBACK=1 and
    OPFORGE_AGENT_INCLUDE_RAW_OBS_TEXT=1 (see
    examples/verl/train_onlinem2w_molmo_qwen3vl_8b_balanced_s30.sh).
    """
    def _flag(name: str, default: bool = False) -> bool:
        v = os.getenv(name)
        if v is None:
            return default
        return v.strip().lower() in ("1", "true", "yes")

    kwargs = dict(
        max_history=int(os.getenv("OPFORGE_AGENT_MAX_HISTORY", default_max_history)),
        use_thinking_model=_flag("OPFORGE_AGENT_USE_THINKING_MODEL", False),
        hist_use_actionable_text=_flag("OPFORGE_AGENT_HIST_USE_ACTIONABLE_TEXT", False),
        env_step_feedback=_flag("OPFORGE_AGENT_ENV_STEP_FEEDBACK", False),
        include_raw_obs_text=_flag("OPFORGE_AGENT_INCLUDE_RAW_OBS_TEXT", False),
    )
    rotl = os.getenv("OPFORGE_AGENT_RAW_OBS_TEXT_LENGTH")
    if rotl is not None and rotl.strip() != "":
        kwargs["raw_obs_text_length"] = int(rotl)
    cns = os.getenv("OPFORGE_AGENT_CONTEXT_NUM_SCREENSHOTS")
    if cns is not None and cns.strip() != "":
        kwargs["context_num_screenshots"] = int(cns)
    return ReACTAgent(**kwargs)


def rollout_verl(verl_rollout_manager, verl_gen_batch):
    """
    assumes verl_gen_batch already did data grouping so we just need to do rollouts
    """
    is_validate = verl_gen_batch.meta_info.get("validate", False)
    rollout_config = verl_rollout_manager.config.actor_rollout_ref.rollout # temperature stuff is also here

    env_configs = []
    llm_agents = []
    llm_engines = []
    _base_urls = [f"http://{addr}/v1" for addr in verl_rollout_manager.server_addresses]

    llm_proxy_client = None
    for i, exinfo in enumerate(verl_gen_batch.non_tensor_batch['extra_info']):
        config_dict = exinfo['env_instance_config']
        env_config = parse_env_config(config_dict)

        if isinstance(env_config, PipelineEnvInstanceConfig):
            # adjust env_config as it will be used to call await env.run(**pipeline_run_config)
            env_config.env_run_config['llm_args']['max_input_tokens'] = rollout_config.prompt_length
            env_config.env_run_config['llm_args']['max_tokens'] = rollout_config.response_length
            env_config.env_run_config['llm_args']['temperature'] = rollout_config.val_kwargs.temperature if is_validate else rollout_config.temperature
            # other fields such as base_url and model_id will be set by vLLMEngineProxyClient during rollout
            env_configs.append(env_config)

            proxy_server_url = verl_rollout_manager.proxy_server_url # this server will route requests to the client!

            llm_proxy_client = vLLMEngineProxyClient(
                proxy_server_url=proxy_server_url,
                engine_base_url=_base_urls[i % len(_base_urls)].replace("/v1/", "").replace("/v1", ""),
                model_id=rollout_config.prometheus.served_model_name,
                api_key="empty",
                # in case prompt_length / response length is not used by the env.run
                # it can also be forced on the proxy side
                max_input_tokens=rollout_config.prompt_length,
                max_tokens=rollout_config.response_length,
                temperature=rollout_config.val_kwargs.temperature if is_validate else rollout_config.temperature,
            )
            llm_engines.append(llm_proxy_client)
            llm_agents.append(None)
        else:
            env_configs.append(env_config)
            llm_agent = _react_agent_from_env(default_max_history=5)
            llm_agents.append(llm_agent)

            llm_engine = AsyncOpenAIAPIEngine(
                base_url=_base_urls[i % len(_base_urls)],
                api_key="empty",
                model_id=rollout_config.prometheus.served_model_name,
                gen_kwargs={
                    'max_completion_tokens': rollout_config.response_length,
                    'max_input_tokens': rollout_config.prompt_length,
                    'temperature': rollout_config.val_kwargs.temperature if is_validate else rollout_config.temperature,
                }
            )
            llm_engines.append(llm_engine)
    if llm_proxy_client is not None:
        llm_proxy_client.set_base_urls([url.replace("/v1/", "").replace("/v1", "") for url in _base_urls])

    ### start rollout
    per_task_timeout = os.getenv("OPFORGE_PER_TASK_TIMEOUT_SECONDS", 1800.0) or os.getenv("OPFORGE_PER_TASK_TIMEOUT_SECONDS_TRAIN", 1800.0)
    if is_validate:
        per_task_timeout = os.getenv("OPFORGE_PER_TASK_TIMEOUT_SECONDS_VAL", 1800.0)
    print(f"[DEBUG] rollout_verl per_task_timeout={per_task_timeout} seconds with {is_validate=}", flush=True)
    per_task_timeout = float(per_task_timeout)
    keep_trajectories = is_validate or os.getenv("OPFORGE_SAVE_TRAIN_TRAJ", "0") == "1"
    print(
        "[MEM] rollout_verl "
        f"is_validate={is_validate} OPFORGE_SAVE_TRAIN_TRAJ={os.getenv('OPFORGE_SAVE_TRAIN_TRAJ', '0')} "
        f"keep_trajectories={keep_trajectories} "
        f"build_pipeline_traj_data={keep_trajectories}",
        flush=True,
    )
    # Cap concurrent in-flight trajectories. train_batch_size*rollout.n can be
    # large (e.g. 48*5=240); firing all at once storms the vLLM rollout endpoint
    # (httpx ConnectTimeout) and the sandbox pool. 0/unset = no cap.
    _max_conc = int(os.getenv("OPFORGE_MAX_CONCURRENT_ROLLOUTS", "0") or 0) or None
    verl_rollout_manager.wake_up()
    trajectories = asyncio.run(rollout_async(
        llm_engines=llm_engines,
        env_instance_configs=env_configs,
        llm_agents=llm_agents,
        group_ids=verl_gen_batch.non_tensor_batch['uid'],
        per_task_timeout=per_task_timeout,
        build_pipeline_traj_data=keep_trajectories,
        max_concurrency=_max_conc,
    ))
    print(
        "[MEM] rollout_verl collected "
        f"trajectories={len(trajectories)} "
        f"io_pairs={sum(len(traj.io_pairs) for traj in trajectories)} "
        f"traj_data_turns={sum(len(traj.data) for traj in trajectories)}",
        flush=True,
    )
    ## clean up request space / generations
    # 1) Wait for vLLM's batch queue to flush (typically 2-3 entries, <1s each).
    #    Without this, abort_all_requests() causes the EngineCore to free KV
    #    cache blocks while in-flight batches still reference them → SIGSEGV.
    # 2) abort_all_requests() cleans up any remaining orphaned vLLM requests.
    # 3) sleep() offloads weights for training.
    if llm_proxy_client is not None:
        proxy_server_status = llm_proxy_client.get_status()
        print(f"vLLM proxy status {proxy_server_status}")
    print("sleeping for 20s to allow in-flight batches to finish and free up resources...")
    time.sleep(20)
    verl_rollout_manager._run_all([
        replica.abort_all_requests() for replica in verl_rollout_manager.rollout_replicas
    ])
    verl_rollout_manager.sleep()
    ### end rollout

    verl_output = verl_post_process(
        trajectories,
        verl_gen_batch,
        verl_config=verl_rollout_manager.config,
        is_validate=is_validate
    )
    if not keep_trajectories:
        # we are in trainng & no trajectories will be saved, verl_output alone is enough
        trajectories = []
        collected = gc.collect()
        print(
            "[MEM] rollout_verl gc after dropping train trajectories "
            f"collected={collected}",
            flush=True,
        )
    return verl_output, trajectories


def rollout_verl_noninteractive(verl_rollout_manager, verl_gen_batch):
    """
    assumes verl_gen_batch already did data grouping so we just need to do rollouts
    """
    is_validate = verl_gen_batch.meta_info.get("validate", False)
    rollout_config = verl_rollout_manager.config.actor_rollout_ref.rollout # temperature stuff is also here

    env_configs = []
    llm_agents = []
    llm_engines = []
    _base_urls = [f"http://{addr}/v1" for addr in verl_rollout_manager.server_addresses]

    for i, exinfo in enumerate(verl_gen_batch.non_tensor_batch['extra_info']):
        env_configs.append({
            'raw_prompt': verl_gen_batch.non_tensor_batch['raw_prompt'][i],
            'reward_model': verl_gen_batch.non_tensor_batch['reward_model'][i],
            'data_source': verl_gen_batch.non_tensor_batch['data_source'][i],
        })

        llm_agent = _react_agent_from_env(default_max_history=0)
        llm_agents.append(llm_agent)

        llm_engine = AsyncOpenAIAPIEngine(
            base_url=_base_urls[i % len(_base_urls)],
            api_key="empty",
            model_id=rollout_config.prometheus.served_model_name,
        )
        llm_engines.append(llm_engine)

    ### start rollout
    verl_rollout_manager.wake_up()
    trajectories = asyncio.run(rollout_dummy_async(
        llm_engines=llm_engines,
        env_instance_configs=env_configs,
        llm_agents=llm_agents,
        group_ids=verl_gen_batch.non_tensor_batch['uid'],
    ))
    verl_rollout_manager.sleep()

    verl_output = verl_post_process(
        trajectories,
        verl_gen_batch,
        verl_config=verl_rollout_manager.config,
        is_validate=is_validate
    )
    return verl_output, trajectories


def _maybe_log_val_trajectories(trainer, trajectories):
    n_traj_to_log = trainer.config.trainer.log_val_generations
    if n_traj_to_log != 0 and "wandb" in trainer.config.trainer.logger:
        import wandb

        # cap n_trajectories to 10 as it could be logging images
        n_traj_to_log = min(n_traj_to_log, 10)
        if not hasattr(trainer, 'val_traj_tables'):
            trainer.val_traj_tables = [None] * n_traj_to_log
    
        trajectories_to_log = trajectories[:n_traj_to_log]
        print(f"Logging {len(trajectories_to_log)} trajectories to wandb")

        # save all traj but log `n_traj_to_log` traj to wandb as tables
        max_traj_to_save = min(len(trajectories), 128) # in case this is slow, cap this
        traj_save_dir = os.path.join(trainer.config.trainer.default_local_dir, 'val_trajs')
        save_raw_trajectories(trajectories[:max_traj_to_save], traj_save_dir, trainer.global_steps)

        # log trajectories to wandb
        trainer.val_traj_tables = render_trajectories_to_wandb(
            wandb_run=wandb,
            trajectories=trajectories_to_log,
            step_idx=trainer.global_steps,
            prefix='val',
            prev_tables_to_combine=trainer.val_traj_tables,
        )
    return
