set -x

### ssh forwarding
# ssh -N -R 0.0.0.0:10001:127.0.0.1:12690 -i <your-key>.pem <user>@172.xxx.xxx.xxx -o ServerAliveInterval=60   -o ServerAliveCountMax=3   -o TCPKeepAlive=yes
# export OPFORGE_VLLM_PROXY_PUBLIC_IP=172.xxx.xxx.xxx # url accessible on AZURE VMs
# export OPFORGE_VLLM_PROXY_PUBLIC_PORT=10001
### frp forwarding
# ./frpc -c <your-frpc-config>.toml
# export OPFORGE_VLLM_PROXY_PUBLIC_IP=172.xxx.xxx.xxx # url accessible on AZURE VMs
# export OPFORGE_VLLM_PROXY_PUBLIC_PORT=30001
# export OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1
export OPFORGE_VLLM_PROXY_PUBLIC_IP=54.xxx.xxx.xxx
export OPFORGE_VLLM_PROXY_PUBLIC_PORT=55554
export OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1


val_dset_fpath=/home/xxx/data/claw-eval-zeroclaw/train_claw_zeroclaw_all.parquet
llm_base_url="http://54.xxx.xxx.xxx:30002/v1" # url accessible on this machine
llm_api_key="empty"
llm_model_id=openforge-claw-qwen30ba3b
model_save_id=$llm_model_id


max_input_tokens=65536
max_tokens=8192
temperature=1.0


n_samples=200
n_parallel=16 # in case judge has rate limit
repeats=3
per_task_timeout=1000


save_dir=outputs/openforgerl_rollouts/claweval0409/zeroclawall-${model_save_id}-minput${max_input_tokens}_mout${max_tokens}_t${temperature}

# note that --agent-max-history and --no-agent-hist-use-actionable-text has no effect in this mode
python examples/inference_async.py \
    --use-vllm-proxy \
    --vllm-proxy-port 10008 \
    --dset-fpath $val_dset_fpath \
    --llm-base-url $llm_base_url \
    --llm-model-id $llm_model_id \
    --llm-api-key $llm_api_key \
    --max-input-tokens $max_input_tokens \
    --max-tokens $max_tokens \
    --temperature $temperature \
    --agent-max-history 5 \
    --no-agent-hist-use-actionable-text \
    --base-save-dir $save_dir \
    --n-repeats $repeats \
    --n-parallel $n_parallel \
    --n-samples $n_samples \
    --per-task-timeout $per_task_timeout
