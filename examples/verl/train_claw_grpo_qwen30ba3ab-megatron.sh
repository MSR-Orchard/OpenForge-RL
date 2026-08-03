set -x

export WANDB_PROJECT=opforge
export WANDB_RUN_GROUP=opforge_claweval

export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN
export VLLM_LOGGING_LEVEL=WARN
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export CUDA_DEVICE_MAX_CONNECTIONS=1 # For megatron communication/computation overlapping
export VLLM_USE_V1=1

unset WORLD_SIZE # training on 1 node
export CUDA_DEVICE_MAX_CONNECTIONS=1 # For megatron communication/computation overlapping
echo 'CUDA_VISIBLE_DEVICES set to ' $CUDA_VISIBLE_DEVICES


# # ssh -N -R 0.0.0.0:10003:127.0.0.1:12691 -i <your-key>.pem <user>@172.xxx.xxx.xxx -o ServerAliveInterval=60   -o ServerAliveCountMax=3   -o TCPKeepAlive=yes
# export OPFORGE_VLLM_PROXY_PUBLIC_IP=172.xxx.xxx.xxx # url accessible on AZURE VMs
# export OPFORGE_VLLM_PROXY_PUBLIC_PORT=10003
### frp forwarding
# ./frpc -c <your-frpc-config>.toml
# export OPFORGE_VLLM_PROXY_PUBLIC_IP=172.xxx.xxx.xxx # url accessible on AZURE VMs
export OPFORGE_VLLM_PROXY_PUBLIC_IP=20.xxx.xxx.xxx # url accessible from the sandboxes
export OPFORGE_VLLM_PROXY_PUBLIC_PORT=30003
export OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1

export OPFORGE_LLM_UTIL_HELPER_PROCESSOR=/data/xxx/models/Qwen/Qwen3-VL-8B-Thinking
export OPFORGE_PER_TASK_TIMEOUT_SECONDS=900.0 # 15 min


N_GPUS=8
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 # for vllm0.11.0 with TP
N_INFER_TENSOR_PARALLEL=4
N_TENSOR_PARALLEL=2
N_CONTEXT_PARALLEL=4
N_EXPERT_MODEL_PARALLEL=8
N_EXPERT_TENSOR_PARALLEL=1
N_PIPELINE_PARALLEL=1
RO_GPU_UTIL=0.6
RO_FREE_CACHE_ENGINE=True


train_dset_fpath=/data/xxx/data/claw-eval-synth/train_claw_all.parquet
val_dset_fpath=/data/xxx/data/claw-eval/val_claw_all.parquet


train_batch_size=8
group_size=8


max_prompt_length=61440
max_response_length=8192


exp_name=opforge-claw-grpo-qwen30ba3b
HF_MODEL_PATH=/data/xxx/checkpoints/claw_sft/qwen3-30b-a3b-claw-sft/checkpoint-xxx


lr=1e-6
offload=True
# max_token_per_gpu=20480
max_token_per_gpu=17408
entropy_coef=0.0
kl_loss_coef=0.001
loss_agg_mode="token-mean"
train_epochs=8


save_freq=40 # about 1 epochs
test_freq=40 # about 1 epoch

val_temperature=1.0
log_val_generations=5


default_local_dir=/home/checkpoints/$WANDB_RUN_GROUP/$exp_name
mv_dir=checkpoints/$WANDB_RUN_GROUP/


mkdir -p logs/$WANDB_RUN_GROUP
rm -f logs/$WANDB_RUN_GROUP/$exp_name.log

## exit if the output directory already exists
if [ -d $default_local_dir ]; then
    echo "Output directory $default_local_dir already exists. Exiting."
    exit 1
fi



#### NOTE: we train WITHOUT reasoning parser to history contains reasoning (yes reasoning parser is also removed during vllm engine hosting at test time)
# +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_parser=deepseek_r1 \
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
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$max_token_per_gpu \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$max_token_per_gpu \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$N_TENSOR_PARALLEL \
    actor_rollout_ref.actor.megatron.context_parallel_size=$N_CONTEXT_PARALLEL \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$N_PIPELINE_PARALLEL \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=$N_EXPERT_MODEL_PARALLEL \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=$N_EXPERT_TENSOR_PARALLEL \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.megatron.param_offload=${offload} \
    actor_rollout_ref.actor.megatron.grad_offload=${offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.masked_softmax_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_dropout_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_aux_loss_coeff=0.01 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_z_loss_coeff=0.001 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coef \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$N_INFER_TENSOR_PARALLEL \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_auto_tool_choice=True \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser=hermes \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.chat_template_content_format=string \
    actor_rollout_ref.rollout.gpu_memory_utilization=$RO_GPU_UTIL \
    actor_rollout_ref.rollout.n=$group_size \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=$RO_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.free_cache_engine=$RO_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.max_num_batched_tokens=$(($max_prompt_length+$max_response_length)) \
    actor_rollout_ref.rollout.val_kwargs.temperature=$val_temperature \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=$N_TENSOR_PARALLEL \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=$N_PIPELINE_PARALLEL \
    actor_rollout_ref.ref.megatron.context_parallel_size=$N_CONTEXT_PARALLEL \
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=$N_EXPERT_MODEL_PARALLEL \
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=$N_EXPERT_TENSOR_PARALLEL \
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=False \
    actor_rollout_ref.ref.megatron.param_offload=${offload} \
    algorithm.use_kl_in_reward=False \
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