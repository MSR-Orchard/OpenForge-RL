import torch
import shutil
import wandb
import os
import json
from PIL import Image
from dataclasses import asdict, dataclass, field
from datasets import load_dataset, load_from_disk, concatenate_datasets
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
)


@dataclass
class CustomScriptArguments(ScriptArguments):
    keep_optimizer_state: bool = field(default=True, metadata={"help": "Whether to keep the global_step folder after training."})
    truncation: str = field(default="error", metadata={"help": "Truncation method."})
    freeze_vision_tower: bool = field(default=False, metadata={"help": "Whether to freeze the vision tower."})
    freeze_merger: bool = field(default=False, metadata={"help": "Whether to freeze the vision projector."})
    train_every_assistant_turn: bool = field(default=False, metadata={"help": "Whether to train on every assistant turn in each sample or only the last assistant turn."})
    dataset_proportions: str = field(default="1.0", metadata={"help": "Proportions of the datasets to mix, separated by comma."})


def load_and_mix_datasets(dataset_names: str, split_names: str, proportions: str):
    mixed_dataset = []
    dataset_names_split = dataset_names.split(",")
    split_names_split = split_names.split(",")
    proportions_split = proportions.split(",")
    assert len(dataset_names_split) == len(split_names_split) == len(proportions_split), \
        f"dataset_names, split_names, and proportions must have the same length, but got {len(dataset_names_split)}, {len(split_names_split)}, {len(proportions_split)}"
    
    for dataset_name, split_name, proportion in zip(dataset_names_split, split_names_split, proportions_split):
        proportion = float(proportion)
        print(f"loading {dataset_name} with {split_name} with proportion {proportion}")
        if split_name.endswith(".parquet"):
            dset_fpath = os.path.join(dataset_name, split_name)
            dataset = load_dataset("parquet", data_files=dset_fpath, split='train')
        else:
            dataset = load_from_disk(dataset_name)
            dataset = dataset[split_name]
        if proportion != 1.0:
            n_to_keep = int(len(dataset) * proportion)
            dataset = dataset.select(range(n_to_keep))
        mixed_dataset.append(dataset)
    ## concatenate
    mixed_dataset = concatenate_datasets(mixed_dataset)
    mixed_dataset = mixed_dataset.shuffle(seed=42)
    return mixed_dataset


def _compute_start_end_pos_for_turn_i(
    processor,
    messages,
    tools,
    images,
    idx: int
):
    # Get tokens for messages up to this point to find the start position
    prefix_messages = messages[: idx + 1]
    prefix_msg_text = processor.apply_chat_template(
        prefix_messages,
        tools=tools or [],
        tokenize=False
    )
    prefix_tokens = processor(
        text=[prefix_msg_text],
        images=images,
        return_tensors="pt",
        padding='do_not_pad',
        truncation='do_not_truncate'
    )['input_ids'][0]

    if idx > 0:
        add_generation_prompt = False
        # if next message is from assistant, then we should add the generation prompt
        # in the previous tokens
        if idx < len(messages) and messages[idx]['role'] == 'assistant':
            add_generation_prompt = True
        prev_msg_text = processor.apply_chat_template(
            messages[:idx],
            tools=tools or [],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        prev_tokens = processor(
            text=[prev_msg_text],
            images=images,
            return_tensors="pt",
            padding='do_not_pad',
            truncation='do_not_truncate'
        )['input_ids'][0]
    else:
        prev_tokens = None

    # Calculate start and end positions
    start_pos = prev_tokens.shape[0] if prev_tokens is not None else 0
    end_pos = prefix_tokens.shape[0]
    return start_pos, end_pos


def tokenize_single(
    processor,
    messages: list[dict],
    tools: list[dict] | None,
    images: list[Image.Image] | None,
    max_length: int,
    train_every_assistant_turn: bool = False,
    truncation: str = "error",
    do_pad: bool = True,
):
    full_text = processor.apply_chat_template(
        messages,
        tools=tools or [],
        tokenize=False
    )
    batch = processor(
        text=[full_text],
        images=None if images is None else [images],
        return_tensors="pt",
        padding='do_not_pad',  # this will be handled maunally later
        truncation='do_not_truncate'
    )
    input_ids = batch['input_ids'][0]
    attention_mask = batch['attention_mask'][0]
    if images is not None:
        pixel_values = batch['pixel_values']
        image_grid_thw = batch['image_grid_thw']
    else:
        pixel_values = None
        image_grid_thw = None

    # Create loss mask by identifying assistant responses
    loss_mask = torch.zeros_like(input_ids, dtype=torch.long)

    ## calculate how many images t
    msg_idx_to_images = {}
    _img_sum = 0
    for i, msg in enumerate(messages):
        content = msg['content']
        assert isinstance(content, list)
        num_images = sum(item['type'] == 'image' for item in content)
        if images is not None:
            msg_idx_to_images[i] = images[:_img_sum+num_images]
        else:
            msg_idx_to_images[i] = None
        _img_sum += num_images

    # Process each message to find assistant responses
    assert messages[-1]['role'] == 'assistant', "The last message must be from the assistant to determine the loss mask correctly."
    if train_every_assistant_turn:
        for i, msg in enumerate(messages):
            start_pos, end_pos = _compute_start_end_pos_for_turn_i(
                processor=processor,
                messages=messages,
                tools=tools,
                images=msg_idx_to_images[i],
                idx=i
            )
            # If this is an assistant message, set loss mask
            if msg["role"] == "assistant":
                loss_mask[start_pos:end_pos] = 1
    else:
        start_pos, end_pos = _compute_start_end_pos_for_turn_i(
            processor=processor,
            messages=messages,
            tools=tools,
            images=msg_idx_to_images[len(messages)-1],
            idx=len(messages)-1
        )
        loss_mask[start_pos:end_pos] = 1

    # Handle sequence length
    sequence_length = input_ids.shape[0]
    if do_pad and sequence_length < max_length:
        # Pad sequences
        pad_token_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0
        padded_input_ids = torch.ones(size=(max_length - sequence_length,), dtype=input_ids.dtype) * pad_token_id
        padded_attention_mask = torch.zeros(size=(max_length - sequence_length,), dtype=attention_mask.dtype)
        padded_loss_mask = torch.zeros(size=(max_length - sequence_length,), dtype=loss_mask.dtype)

        input_ids = torch.cat((input_ids, padded_input_ids))
        attention_mask = torch.cat((attention_mask, padded_attention_mask))
        loss_mask = torch.cat((loss_mask, padded_loss_mask))
    elif sequence_length > max_length:
        if truncation == "left":
            input_ids = input_ids[-max_length :]
            attention_mask = attention_mask[-max_length :]
            loss_mask = loss_mask[-max_length :]
        elif truncation == "right":
            input_ids = input_ids[: max_length]
            attention_mask = attention_mask[: max_length]
            loss_mask = loss_mask[: max_length]
        elif truncation == "error":
            raise ValueError(f"{sequence_length=} is larger than {max_length=}")
        else:
            raise ValueError(f"Unknown truncation method {truncation}")

    
    # loss mask become labels
    labels = input_ids.clone()
    labels[loss_mask == 0] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100  #
    image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    labels[labels == image_token_id] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "labels": labels,
    }


def _is_qwen3_vl_config(config) -> bool:
    architectures = getattr(config, "architectures", None) or []
    return (
        getattr(config, "model_type", None) == "qwen3_vl"
        or any("Qwen3VL" in architecture for architecture in architectures)
    )


def _patch_qwen3vl(model_name_or_path: str, trust_remote_code: bool = False) -> bool:
    """Apply Qwen3-VL-specific training kernels before the model is loaded."""
    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if not _is_qwen3_vl_config(config):
        print(f"Detected model_type={getattr(config, 'model_type', None)!r}; skipping Qwen3-VL patches.")
        return False

    # Patch Qwen3-VL with Liger kernels BEFORE building the model. The key win is
    # fused_linear_cross_entropy: it computes the LM loss without ever materializing
    # the full [seq_len, 151936] logits tensor (~16GB bf16 / ~33GB fp32 at 44k seq).
    # model=None patches the module classes so the from_pretrained below picks them up.
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl

    apply_liger_kernel_to_qwen3_vl()  # rope+rms_norm+fused_linear_cross_entropy (defaults)

    # B200 (Blackwell) FIX: the vision patch-embed is an nn.Conv3d whose cuDNN
    # kernel falls back to a catastrophically slow path on sm_100. Since
    # kernel_size == stride, no padding/dilation, and groups == 1, that Conv3d is
    # exactly a per-patch linear projection.
    import torch.nn.functional as _F
    from transformers.models.qwen3_vl import modeling_qwen3_vl as _qwen3vl

    def _fast_patch_embed_forward(self, hidden_states):
        expected_patch_width = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        if (
            tuple(self.proj.kernel_size) != tuple(self.proj.stride)
            or tuple(self.proj.padding) != (0, 0, 0)
            or tuple(self.proj.dilation) != (1, 1, 1)
            or self.proj.groups != 1
            or self.proj.weight[0].numel() != expected_patch_width
            or hidden_states.numel() % expected_patch_width != 0
        ):
            raise RuntimeError("Qwen3-VL fast patch embed assumptions no longer hold; disable _patch_qwen3vl().")

        w = self.proj.weight.reshape(self.embed_dim, -1)
        return _F.linear(hidden_states.reshape(-1, w.shape[1]).to(w.dtype), w, self.proj.bias)

    _qwen3vl.Qwen3VLVisionPatchEmbed.forward = _fast_patch_embed_forward
    print("Applied Qwen3-VL Liger kernels and fast vision patch embedding.")
    return True


class LigerSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.args.use_liger_kernel and "labels" in inputs:
            # Liger's Qwen3-VL forward defaults to skip_logits=True only in
            # training mode. Force it for eval too; otherwise eval materializes
            # the full [seq, vocab] logits tensor and OOMs on long samples.
            inputs = {**inputs, "skip_logits": True}
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def _get_module_by_path(root, path: str):
    module = root
    for attr in path.split("."):
        if not hasattr(module, attr):
            return None
        module = getattr(module, attr)
    return module


def _find_first_module(root, paths: tuple[str, ...]):
    for path in paths:
        module = _get_module_by_path(root, path)
        if module is not None and hasattr(module, "parameters"):
            return path, module
    return None, None


def _set_requires_grad(params, requires_grad: bool) -> int:
    params = list(params)
    for param in params:
        param.requires_grad = requires_grad
    return sum(param.numel() for param in params)


def _set_named_requires_grad(named_params, requires_grad: bool, skip_prefixes: tuple[str, ...] = ()) -> tuple[int, int]:
    changed_params = []
    skipped_params = []
    for name, param in named_params:
        should_skip = any(name == prefix or name.startswith(prefix + ".") for prefix in skip_prefixes)
        if should_skip:
            skipped_params.append(param)
            continue
        param.requires_grad = requires_grad
        changed_params.append(param)

    changed_count = sum(param.numel() for param in changed_params)
    skipped_count = sum(param.numel() for param in skipped_params)
    return changed_count, skipped_count


def _find_vision_tower(model):
    # Qwen VL moved `visual` under `model` in newer Transformers releases.
    return _find_first_module(
        model,
        (
            "model.visual",
            "visual",
            "model.vision_tower",
            "vision_tower",
            "model.vision_model",
            "vision_model",
        ),
    )


def _find_vision_merger(model, vision_tower=None):
    if vision_tower is not None:
        path, module = _find_first_module(
            vision_tower,
            (
                "merger",
                "multi_modal_projector",
                "mm_projector",
                "visual_projection",
                "projector",
            ),
        )
        if module is not None:
            return path, module

    return _find_first_module(
        model,
        (
            "model.visual.merger",
            "visual.merger",
            "model.multi_modal_projector",
            "multi_modal_projector",
            "model.mm_projector",
            "mm_projector",
            "model.visual_projection",
            "visual_projection",
            "model.projector",
            "projector",
        ),
    )


def _log_trainable_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    trainable_pct = 100.0 * trainable / total if total else 0.0
    print(f"Trainable parameters: {trainable:,}/{total:,} ({trainable_pct:.2f}%).")


def configure_vision_tower(model, freeze_vision_tower: bool, freeze_merger: bool):
    if not freeze_vision_tower and not freeze_merger:
        _log_trainable_parameters(model)
        return

    vision_path, vision_tower = _find_vision_tower(model)
    if vision_tower is None:
        raise ValueError(
            "Requested vision freezing, but no vision tower was found. "
            "Checked common paths: model.visual, visual, model.vision_tower, "
            "vision_tower, model.vision_model, vision_model."
        )

    merger_path, merger = _find_vision_merger(model, vision_tower)

    if freeze_vision_tower:
        skip_prefixes = () if freeze_merger or merger is None else (merger_path,)
        frozen_count, skipped_count = _set_named_requires_grad(
            vision_tower.named_parameters(),
            False,
            skip_prefixes=skip_prefixes,
        )
        if skipped_count:
            print(
                f"Freezing vision tower at {vision_path} with {frozen_count:,} parameters; "
                f"leaving {skipped_count:,} merger/projector parameters trainable."
            )
        else:
            print(f"Freezing vision tower at {vision_path} with {frozen_count:,} parameters.")

    if freeze_merger:
        if merger is None:
            raise ValueError(
                "Requested merger/projector freezing, but no merger/projector module was found. "
                "Checked common Qwen/LLaVA-style projector paths."
            )
        frozen_count = _set_requires_grad(merger.parameters(), False)
        print(f"Freezing vision merger/projector at {merger_path} with {frozen_count:,} parameters.")

    _log_trainable_parameters(model)


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    training_args.gradient_checkpointing_kwargs = dict(use_reentrant=False)
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    ################
    # Model, Tokenizer & Processor
    ################
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=torch_dtype,
        device_map=None,
        quantization_config=None,
    )
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code
    )

    ################
    # Dataset
    ################
    train_dataset = load_and_mix_datasets(
        script_args.dataset_name,
        script_args.dataset_train_split,
        script_args.dataset_proportions,
    )
    if training_args.eval_strategy != "no":
        eval_dataset = load_and_mix_datasets(
            script_args.dataset_name,
            script_args.dataset_test_split,
            script_args.dataset_proportions,
        )
    else:
        eval_dataset = None

    # No pre-tokenization cache: per-sample pixel_values are hundreds of MB,
    # which overflow pyarrow's int32 list-offset limit and would make a ~1.8 TB
    # cache.
    print(f"Dataset stats: {len(train_dataset)=}" + ("" if eval_dataset is None else f", {len(eval_dataset)=}"))

    ################
    # On-the-fly collator: tokenize + image-process each raw example here, and
    # pad each batch to its own longest sequence (with bsz=1 this means NO
    # padding at all). Runs in the dataloader worker processes.
    ################
    pad_token_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0

    def collate_fn_onthefly(examples):
        max_length = training_args.max_length
        truncation = script_args.truncation
        train_every_assistant_turn = script_args.train_every_assistant_turn

        processed = []
        for ex in examples:
            messages = ex["messages"]
            images = ex.get("images")
            if ex.get("tools") is not None:
                tools = ex["tools"]
            else:
                tools = json.loads(ex["tools_str"]) if ex.get("tools_str") else None
            processed.append(tokenize_single(
                processor, messages, tools, images, max_length,
                train_every_assistant_turn=train_every_assistant_turn,
                truncation=truncation, do_pad=False,
            ))

        maxlen = max(d["input_ids"].size(0) for d in processed)

        def rpad(seqs, val):
            out = []
            for s in seqs:
                if s.size(0) < maxlen:
                    s = torch.cat([s, torch.full((maxlen - s.size(0),), val, dtype=s.dtype)])
                out.append(s)
            return torch.stack(out)

        batch = {
            "input_ids": rpad([d["input_ids"] for d in processed], pad_token_id),
            "attention_mask": rpad([d["attention_mask"] for d in processed], 0),
            "labels": rpad([d["labels"] for d in processed], -100),
        }
        pvs = [d["pixel_values"] for d in processed if d["pixel_values"] is not None]
        grids = [d["image_grid_thw"] for d in processed if d["image_grid_thw"] is not None]
        if pvs:
            batch["pixel_values"] = torch.cat(pvs, dim=0)
            batch["image_grid_thw"] = torch.cat(grids, dim=0)
        return BatchFeature(batch)

    ################
    # Training
    ################
    qwen3vl_patched = _patch_qwen3vl(model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code)
    if qwen3vl_patched:
        # Liger's Qwen3-VL fused CE returns loss with logits=None during training.
        # This tells TRL's compute_loss to skip logits-based mean_token_accuracy.
        training_args.use_liger_kernel = True

    model = AutoModelForVision2Seq.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
    )
    configure_vision_tower(
        model,
        freeze_vision_tower=script_args.freeze_vision_tower,
        freeze_merger=script_args.freeze_merger,
    )
    trainer_cls = LigerSFTTrainer if qwen3vl_patched else SFTTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        data_collator=collate_fn_onthefly,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.tokenizer,
    )

    trainer.train()

    print("Updating wandb config")
    print(f'checking {trainer.accelerator.is_main_process=}')
    if wandb.run is not None and trainer.accelerator.is_main_process:
        run_args = {
            "script_args": asdict(script_args),
            "training_args": asdict(training_args),
            "model_args": asdict(model_args)
        }
        wandb.config.update(run_args)
        wandb_run_id = wandb.run.id
        # save the id
        wandb_save_fpath = os.path.join(training_args.output_dir, "wandb_rid.txt")
        with open(wandb_save_fpath, "w", encoding="utf-8") as fwrite:
            fwrite.write(wandb_run_id)
    
    ### save processor at every ckpt dir for easier loading later
    if trainer.accelerator.is_main_process:
        for ckpt_dir in os.listdir(training_args.output_dir):
            ckpt_dir_path = os.path.join(training_args.output_dir, ckpt_dir)
            if not os.path.isdir(ckpt_dir_path):
                continue
            if 'checkpoint' in ckpt_dir: 
                print(f"saving processor to {ckpt_dir_path}")
                processor.save_pretrained(ckpt_dir_path)
    
    ### TODO: remove global ckpt if flagged
    if not script_args.keep_optimizer_state and trainer.accelerator.is_main_process:
        for ckpt_dir in os.listdir(training_args.output_dir):
            ckpt_dir_path = os.path.join(training_args.output_dir, ckpt_dir)
            if not os.path.isdir(ckpt_dir_path):
                continue
            if 'checkpoint' in ckpt_dir: 
                for optimizer_dir in os.listdir(ckpt_dir_path):
                    if 'global_step' in optimizer_dir:
                        optimizer_dir_path = os.path.join(ckpt_dir_path, optimizer_dir)
                        print(f"removing global ckpt from {optimizer_dir_path}")
                        shutil.rmtree(optimizer_dir_path)
                        break
