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
    PORT=12660
fi
echo "Using port $PORT"


### model configs
N_GPUS=2
model_path=/data/xxx/checkpoints/opforge_claweval/qwen3-30b-a3b-claw-grpo/global_step_xxx/actor/huggingface
model_id=openforge-claw-qwen30ba3b


#### NOTICE THE FOLLOWING DOES NOT HAVE A REASONING PARSER INTENTIONALLY
# --max-model-len $MAX_SEQ_LEN \
# --reasoning-parser deepseek_r1 \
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
--tool-call-parser hermes \
--enable-auto-tool-choice \
--enable-log-requests