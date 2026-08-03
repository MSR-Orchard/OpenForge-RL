set -x

export WANDB_PROJECT=opforge
export WANDB_RUN_GROUP=opforge_browser

export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN
export VLLM_LOGGING_LEVEL=WARN
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export CUDA_DEVICE_MAX_CONNECTIONS=1 # For megatron communication/computation overlapping
export VLLM_USE_V1=1

unset WORLD_SIZE # training on 1 node
echo 'CUDA_VISIBLE_DEVICES set to ' $CUDA_VISIBLE_DEVICES

### frp forwarding
# ./frpc -c <your-frpc-config>.toml
export OPFORGE_VLLM_PROXY_PUBLIC_IP=54.xxx.xxx.xxx
export OPFORGE_VLLM_PROXY_PUBLIC_PORT=30006

export OPFORGE_LLM_UTIL_HELPER_PROCESSOR=/data/xxx/models/Qwen/Qwen3-VL-8B-Thinking
export OPFORGE_PER_TASK_TIMEOUT_SECONDS=900.0
export OPFORGE_PER_TASK_TIMEOUT_SECONDS_VAL=900.0

export OPFORGE_VLLM_PROXY_RECORD_ORIGINAL_REQUEST=0
export OPFORGE_VLM_PIXEL_VALUES_DTYPE=bf16
export MALLOC_TRIM_THRESHOLD_=131072
export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1

### agent config for the TRAINING rollout -- MUST match inference
### (examples/inference/run_browser_om2w.sh): max_history=3, thinking model,
### history-as-actionable-text.
### ENV_STEP_FEEDBACK / INCLUDE_RAW_OBS_TEXT default OFF repo-wide (claw_eval,
### osworld and terminal envs publish their own info['error'] / info['raw_obs'],
### and an always-on block would rewrite THEIR prompts). browser opts in here --
### do not drop these two.
export OPFORGE_AGENT_MAX_HISTORY=3
export OPFORGE_AGENT_USE_THINKING_MODEL=true
export OPFORGE_AGENT_HIST_USE_ACTIONABLE_TEXT=true
export OPFORGE_AGENT_ENV_STEP_FEEDBACK=1
export OPFORGE_AGENT_INCLUDE_RAW_OBS_TEXT=1
export OPFORGE_MAX_CONCURRENT_ROLLOUTS=48


N_GPUS=8
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 # for vllm0.11.0 with TP
RO_GPU_UTIL=0.6
RO_FREE_CACHE_ENGINE=True
RAY_OBJECT_STORE_MEMORY=${RAY_OBJECT_STORE_MEMORY:-100000000000}


### rollout parquets. Build them with openforgeenvs/onlinem2w-molmo/prepare_dataset.py
### (--reward-mode openwebrl_actionhistory for train; see examples/inference/run_browser_om2w.sh
### for the inference-side invocation).
train_dset_fpath=/data/xxx/data/browser/train_browser_all.parquet
val_dset_fpath=/data/xxx/data/browser/val_browser_all.parquet


train_batch_size=12
group_size=5


max_prompt_length=16384
max_response_length=2048


exp_name=opforge-browser-grpo-qwen3vl8b
HF_MODEL_PATH=/data/xxx/models/Qwen/Qwen3-VL-8B-Thinking


lr=1e-6
ALL_OFFLOAD=${ALL_OFFLOAD:-True}
GEN_TP=${GEN_TP:-2}
CP=${CP:-1}
TP=${TP:-2}
PP=${PP:-1}
max_token_per_gpu=18432
ppo_mini_batch_size=60
entropy_coef=0.001
kl_loss_coef=0.01
loss_agg_mode="token-mean"
train_epochs=5


save_freq=20
test_freq=20
export OPFORGE_SAVE_TRAIN_TRAJ=0
export OPFORGE_SAVE_TRAIN_TRAJ_FREQ=10

val_temperature=1.0
log_val_generations=0


default_local_dir=/home/checkpoints/$WANDB_RUN_GROUP/$exp_name
mv_dir=checkpoints/$WANDB_RUN_GROUP/


mkdir -p logs/$WANDB_RUN_GROUP
rm -f logs/$WANDB_RUN_GROUP/$exp_name.log

## exit if the output directory already exists
if [ -d $default_local_dir ]; then
    echo "Output directory $default_local_dir already exists. Exiting."
    exit 1
fi



#### NOTE: unlike computeruse, we train WITHOUT a reasoning/tool-call parser.
#### The browser env parses raw <think> / <tool_call> text out of message.content
#### itself; enabling either parser empties content and every turn scores a
#### format error. Keep this in sync with examples/vllm/deploy_openforge-browser.sh.
python3 -m verl.trainer.main_ppo --config-path=config \
    --config-name='ppo_megatron_trainer.yaml'\
    algorithm.adv_estimator=grpo \
    data.train_files=$train_dset_fpath \
    data.val_files=$val_dset_fpath \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=True \
    actor_rollout_ref.model.path=$HF_MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.lr_decay_style='constant' \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$max_token_per_gpu \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$max_token_per_gpu \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.megatron.context_parallel_size=$CP \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$PP \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TP \
    actor_rollout_ref.actor.megatron.context_parallel_size=$CP \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.megatron.param_offload=$ALL_OFFLOAD \
    actor_rollout_ref.actor.megatron.optimizer_offload=$ALL_OFFLOAD \
    actor_rollout_ref.actor.megatron.grad_offload=$ALL_OFFLOAD \
    actor_rollout_ref.ref.megatron.param_offload=$ALL_OFFLOAD \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coef \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=$RO_GPU_UTIL \
    actor_rollout_ref.rollout.n=$group_size \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=$(($max_prompt_length+$max_response_length)) \
    actor_rollout_ref.rollout.enforce_eager=$RO_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.free_cache_engine=$RO_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.val_kwargs.temperature=$val_temperature \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=False \
    algorithm.use_kl_in_reward=False \
    +ray_kwargs.ray_init.object_store_memory=$RAY_OBJECT_STORE_MEMORY \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$WANDB_PROJECT \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$save_freq \
    trainer.test_freq=$test_freq \
    trainer.total_epochs=$train_epochs \
    trainer.default_local_dir=$default_local_dir \
    actor_rollout_ref.actor.checkpoint.save_contents="['model', 'extra']" \
    trainer.log_val_generations=$log_val_generations $@


if [ $? -eq 0 ]; then
    cp $0 $default_local_dir/train.sh
    mv $default_local_dir $mv_dir
fi
