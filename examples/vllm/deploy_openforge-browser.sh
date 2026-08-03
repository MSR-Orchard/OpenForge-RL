set -x

### check if CUDA_VISIBLE_DEVICES is set
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "CUDA_VISIBLE_DEVICES is not set"
    exit 1
fi
echo "CUDA_VISIBLE_DEVICES is set to $CUDA_VISIBLE_DEVICES"

### use port from cmd, default to 15853
PORT=$1
if [ -z "$PORT" ]; then
    PORT=15853
fi
echo "Using port $PORT"


### model configs
N_GPUS=1
model_path=/data/xxx/models/Qwen/Qwen3-VL-8B-Thinking
model_id=openforge-browser-qwen3vl8b


#### NOTICE: NO --tool-call-parser AND NO --reasoning-parser, INTENTIONALLY.
# Unlike claw / computeruse, the browser env parses the raw <think> and
# <tool_call> TEXT out of message.content itself
# (openforgeenvs/onlinem2w-molmo/projection.py). Either parser moves that text
# into message.reasoning / message.tool_calls and leaves content empty, so the
# env sees nothing, charges a format error every turn, and the rollout dies on
# the format-error gate (max_consecutive_format_errors=3, penalty -1.0).
# --reasoning-parser qwen3 \
# --tool-call-parser hermes \
# --enable-auto-tool-choice \
python -m vllm.entrypoints.openai.api_server \
--host 0.0.0.0 \
--port $PORT \
--max-model-len 65536 \
--enable-chunked-prefill \
--enable-prefix-caching \
--disable-cascade-attn \
--trust-remote-code \
--tensor-parallel-size $N_GPUS \
--gpu-memory-utilization 0.95 \
--dtype bfloat16 \
--served-model-name $model_id \
--model $model_path \
--enable-log-requests
