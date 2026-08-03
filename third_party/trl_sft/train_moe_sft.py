import torch
import shutil
import wandb
import os
import torch
import json
import copy
from dataclasses import asdict, dataclass, field
from datasets import load_dataset, load_from_disk, concatenate_datasets
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
)


class LigerSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.args.use_liger_kernel and "labels" in inputs:
            inputs = {**inputs, "skip_logits": True}
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


@dataclass
class CustomScriptArguments(ScriptArguments):
    keep_optimizer_state: bool = field(default=True, metadata={"help": "Whether to keep the global_step folder after training."})
    truncation: str = field(default="error", metadata={"help": "Truncation method."})
    train_every_assistant_turn: bool = field(default=False, metadata={"help": "Whether to train on every assistant turn in each sample or only the last assistant turn."})
    dataset_proportions: str = field(default="1.0", metadata={"help": "Proportions of the datasets to mix, separated by comma."})
    freeze_router: bool = field(default=True, metadata={"help": "Whether to freeze the router layers."})


def load_and_mix_datasets(dataset_names: str, split_names: str, proportions: str):
    mixed_dataset = []
    dataset_names_split = dataset_names.split(",")
    split_names_split = split_names.split(",")
    proportions_split = proportions.split(",")
    assert len(dataset_names_split) == len(split_names_split) == len(proportions_split), \
        f"dataset_names, split_names, and proportions must have the same length, but got {len(dataset_names_split)}, {len(split_names_split)}, {len(proportions_split)}"
    
    for dataset_name, split_name, proportion in zip(dataset_names_split, split_names_split, proportions_split):
        proportion = float(proportion)
        if '.parquet' in split_name:
            # ignores the dataset name
            dset_fpath = os.path.join(dataset_name, split_name)
            print(f"loading {split_name} with proportion {proportion}")
            dataset = load_dataset("parquet", data_files=dset_fpath)
            dataset = dataset['train']
        else:
            print(f"loading {dataset_name} with {split_name} with proportion {proportion}")
            dataset_path = os.path.join(dataset_name, split_name)
            dataset = load_from_disk(dataset_path)
        if proportion != 1.0:
            n_to_keep = int(len(dataset) * proportion)
            dataset = dataset.select(range(n_to_keep))
        mixed_dataset.append(dataset)
    ## concatenate
    mixed_dataset = concatenate_datasets(mixed_dataset)
    mixed_dataset = mixed_dataset.shuffle(seed=42)
    return mixed_dataset

_PRINT_ONCE = False
def _remove_multiple_contents_per_turn(messages):
    global _PRINT_ONCE
    fixed_messages = copy.deepcopy(messages)
    for turn in fixed_messages:
        if isinstance(turn['content'], str):
            continue
        elif isinstance(turn['content'], list):
            if not _PRINT_ONCE:
                print("Warning: Detected multiple contents in a turn. Joining them into one content. This is a temporary fix and may not be ideal for all cases.")
                _PRINT_ONCE = True
            joined_content = ""
            for content in turn['content']:
                assert content['type'] == 'text', f"Unexpected content type: {content['type']}"
                joined_content += content['text'] + "\n"
            turn['content'] = joined_content.strip() # remove trailing newline
    return fixed_messages


def _compute_start_end_pos_for_turn_i(
    tokenizer,
    messages,
    tools,
    idx: int
):
    # Get tokens for messages up to this point to find the start position
    prefix_messages = messages[: idx + 1]
    prefix_tokens = tokenizer.apply_chat_template(
        prefix_messages,
        tools=tools or [],
        tokenize=True,
        return_tensors="pt",
        padding='do_not_pad',
        truncation='do_not_truncate'
    )[0]

    if idx > 0:
        add_generation_prompt = False
        # if next message is from assistant, then we should add the generation prompt
        # in the previous tokens
        if idx < len(messages) and messages[idx]['role'] == 'assistant':
            add_generation_prompt = True
        prev_tokens = tokenizer.apply_chat_template(
            messages[:idx],
            tools=tools or [],
            tokenize=True,
            return_tensors="pt",
            padding='do_not_pad',
            truncation='do_not_truncate',
            add_generation_prompt=add_generation_prompt,
        )[0]
    else:
        prev_tokens = None

    # Calculate start and end positions
    start_pos = prev_tokens.shape[0] if prev_tokens is not None else 0
    end_pos = prefix_tokens.shape[0]
    return start_pos, end_pos


def _is_qwen3_moe_config(config) -> bool:
    architectures = getattr(config, "architectures", None) or []
    return (
        getattr(config, "model_type", None) == "qwen3_moe"
        or any("Qwen3Moe" in architecture for architecture in architectures)
    )


def _patch_qwen3_moe(model_name_or_path: str, trust_remote_code: bool = False) -> bool:
    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if not _is_qwen3_moe_config(config):
        print(f"Detected model_type={getattr(config, 'model_type', None)!r}; skipping Qwen3-MoE Liger patches.")
        return False

    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_moe

    apply_liger_kernel_to_qwen3_moe()
    print("Applied Qwen3-MoE Liger kernels.")
    return True


def tokenize_single(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None,
    max_length: int,
    train_every_assistant_turn: bool = False,
    truncation: str = "error",
    do_pad: bool = True,
):
    messages = _remove_multiple_contents_per_turn(messages)
    input_ids = tokenizer.apply_chat_template(
        messages,
        tools=tools or [],
        tokenize=True,
        return_tensors="pt",
        padding='do_not_pad',
        truncation='do_not_truncate'
    )[0]
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    # Create loss mask by identifying assistant responses
    loss_mask = torch.zeros_like(input_ids, dtype=torch.long)

    # Process each message to find assistant responses
    assert messages[-1]['role'] == 'assistant', "The last message must be from the assistant to determine the loss mask correctly."
    if train_every_assistant_turn:
        for i, msg in enumerate(messages):
            start_pos, end_pos = _compute_start_end_pos_for_turn_i(
                tokenizer=tokenizer,
                messages=messages,
                tools=tools,
                idx=i
            )
            # If this is an assistant message, set loss mask
            if msg["role"] == "assistant":
                loss_mask[start_pos:end_pos] = 1
    else:
        start_pos, end_pos = _compute_start_end_pos_for_turn_i(
            tokenizer=tokenizer,
            messages=messages,
            tools=tools,
            idx=len(messages)-1
        )
        loss_mask[start_pos:end_pos] = 1
    

    # Handle sequence length
    sequence_length = input_ids.shape[0]
    if do_pad and sequence_length < max_length:
        # Pad sequences
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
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
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }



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
        torch_dtype=torch_dtype,
        device_map=None,
        quantization_config=None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code
    )

    qwen3_moe_patched = _patch_qwen3_moe(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
    )
    if qwen3_moe_patched:
        training_args.use_liger_kernel = True

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
    )
    model.config.use_cache = False

    # ################
    # # Create a data collator to encode text and image pairs
    # ################
    def collate_fn(examples):
        messages_list = [example['messages'] for example in examples]
        tools_list = []
        for example in examples:
            if 'tools' in example:
                tools_list.append(example['tools'])
            else:
                tools = json.loads(example['tools_str']) if example['tools_str'] else None
                tools_list.append(tools)
        max_length = training_args.max_length
        truncation = script_args.truncation
        train_every_assistant_turn = script_args.train_every_assistant_turn

        processed_data = []
        for messages, tools in zip(messages_list, tools_list):
            processed_data.append(tokenize_single(
                tokenizer,
                messages,
                tools,
                max_length,
                train_every_assistant_turn,
                truncation,
                do_pad=False,
            ))

        batch_max_length = max(data['input_ids'].shape[0] for data in processed_data)
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        def right_pad(tensors, pad_value):
            padded_tensors = []
            for tensor in tensors:
                if tensor.shape[0] < batch_max_length:
                    pad = torch.full(
                        size=(batch_max_length - tensor.shape[0],),
                        fill_value=pad_value,
                        dtype=tensor.dtype,
                    )
                    tensor = torch.cat((tensor, pad))
                padded_tensors.append(tensor)
            return torch.stack(padded_tensors)

        all_input_ids = right_pad([data['input_ids'] for data in processed_data], pad_token_id)
        all_attention_mask = right_pad([data['attention_mask'] for data in processed_data], 0)
        all_labels = right_pad([data['labels'] for data in processed_data], -100)
        
        return BatchFeature({
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        })

    ################
    # Dataset
    ################
    # dataset = load_from_disk(script_args.dataset_name)
    # train_dataset = dataset[script_args.dataset_train_split]
    # eval_dataset = dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None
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
        print(f"Dataset stats: {len(train_dataset)=}, {len(eval_dataset)=}")
    else:
        eval_dataset = None
        print(f"Dataset stats: {len(train_dataset)=}. No eval dset set.")
    for sample in train_dataset:
        if sample['images'] is None:
            print('Detected text only dataset')
        else:
            print('Detected multimodal dataset')
        break
    
    
    ################
    # freezing layers
    ################
    # freeze router layers if specified
    if script_args.freeze_router:
        print("Freezing router layers...")
        for name, param in model.named_parameters():
            if "gate." in name or "router." in name:
                param.requires_grad = False
                print(f"Froze {name}")

    ################
    # Training
    ################
    trainer_cls = LigerSFTTrainer if qwen3_moe_patched else SFTTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        data_collator=collate_fn,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        # peft_config=get_peft_config(model_args),
    )

    trainer.train()
     
    ### save processor at every ckpt dir for easier loading later
    if trainer.accelerator.is_main_process:
        for ckpt_dir in os.listdir(training_args.output_dir):
            ckpt_dir_path = os.path.join(training_args.output_dir, ckpt_dir)
            if not os.path.isdir(ckpt_dir_path):
                continue
            if 'checkpoint' in ckpt_dir: 
                print(f"saving processor to {ckpt_dir_path}")
                tokenizer.save_pretrained(ckpt_dir_path)
    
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
