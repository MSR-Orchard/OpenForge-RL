set -x

### check if CUDA_VISIBLE_DEVICES is set
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "CUDA_VISIBLE_DEVICES is not set"
    exit 1
fi
echo "CUDA_VISIBLE_DEVICES is set to $CUDA_VISIBLE_DEVICES"

### use port from cmd, default to 12345
PORT=$1
if [ -z "$PORT" ]; then
    PORT=12611
fi
echo "Using port $PORT"


### model configs
N_GPUS=1
model_path=/data/xxx/checkpoints/osworld_sft/qwen3-vl-8b-thinking-osworld-sft/checkpoint-xxx
model_id=openforge-computeruse-qwen3vl8b


python -m vllm.entrypoints.openai.api_server \
--host 0.0.0.0 \
--port $PORT \
--enable-chunked-prefill \
--enable-prefix-caching \
--disable-cascade-attn \
--trust-remote-code \
--tensor-parallel-size $N_GPUS \
--gpu-memory-utilization 0.95 \
--dtype bfloat16 \
--served-model-name $model_id \
--model $model_path \
--reasoning-parser qwen3 \
--tool-call-parser hermes \
--enable-auto-tool-choice \
--enable-log-requests