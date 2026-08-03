set -x

### Online-Mind2Web (300 fulltest) e2e inference for the browser domain.
### Eval = AgentTrek, computed IN-ENV (--reward-mode agenttrek), so the run's own
### success_rate IS the OM2W score -- no separate judge pass.
###
### Host the policy model first:
###   CUDA_VISIBLE_DEVICES=0 bash examples/vllm/deploy_openforge-browser.sh
###
### NOTE: no --use-vllm-proxy here (unlike claweval). The browser agent loop runs
### client-side in ReACTAgent, so it talks to the model endpoint directly; only
### harnesses that run INSIDE the sandbox need the recording proxy.

export OPFORGE_PER_TASK_TIMEOUT_SECONDS=900.0


### orchestrator / sandbox (orchard_env)
orchestrator_url="http://20.xxx.xxx.xxx:80"
orchestrator_api_key=$SANDBOX_API_KEY
env_image="xxx/onlinem2w-molmo-env:latest"


### policy model
llm_base_url="http://54.xxx.xxx.xxx:30001/v1"   # url accessible on this machine
llm_api_key="empty"
llm_model_id=openforge-browser-qwen3vl8b
model_save_id=$llm_model_id


### prompt_variant=qwen -> 1000-grid INTEGER coords, what base Qwen3-VL emits.
### 'kimi' ([0,1] normalized floats) is only for the kimi-SFT/RL lineage.
prompt_variant=qwen

### browser-use Cloud. BROWSERUSE_PIN_VIEWPORT=1 is baked into $env_image, which
### is what actually pins screenshots to 1280x720 -- sandbox creation has no
### runtime env passthrough, so exporting it here would NOT reach the pod.
export BROWSERUSE_API_KEY=bu_xxx

### in-env AgentTrek judge
eval_model=o4-mini
eval_base_url="https://rolloutserv-foundry.services.ai.azure.com/openai/v1"
eval_api_key=xxx


max_steps=30
max_input_tokens=60000
max_tokens=4096
temperature=0.6
top_p=0.95
top_k=20

n_samples=300
n_parallel=12
repeats=1


### data prep: raw OM2W parquet -> rollout parquet (bakes orchestrator, env
### image, judge config and step limit into every row).
raw_dset_fpath=openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet
val_dset_fpath=data/tmp/browser/om2w_test_${model_save_id}.parquet
mkdir -p $(dirname $val_dset_fpath)

python openforgeenvs/onlinem2w-molmo/prepare_dataset.py \
    --input $raw_dset_fpath \
    --output $val_dset_fpath \
    --deny-report "" \
    --orchestrator-url $orchestrator_url \
    --orchestrator-api-key $orchestrator_api_key \
    --env-image $env_image \
    --sandbox-cpu 2 \
    --sandbox-memory 6Gi \
    --max-steps $max_steps \
    --viewport-width 1280 \
    --viewport-height 720 \
    --browser-backend browseruse \
    --browseruse-api-key $BROWSERUSE_API_KEY \
    --prompt-variant $prompt_variant \
    --reward-mode agenttrek \
    --eval-model $eval_model \
    --eval-base-url $eval_base_url \
    --eval-api-key $eval_api_key


save_dir=outputs/rollouts/browser/om2w-${model_save_id}-h3-step${max_steps}-minput${max_input_tokens}_mout${max_tokens}_t${temperature}

### NOTE: inference_async_streaming.py SKIPS the run entirely if result.json
### already exists under $save_dir ("result.json found, skipping rollout").
### Delete $save_dir to force a real re-run.
python examples/inference_async_streaming.py \
    --dset-fpath $val_dset_fpath \
    --llm-base-url $llm_base_url \
    --llm-model-id $llm_model_id \
    --llm-api-key $llm_api_key \
    --max-input-tokens $max_input_tokens \
    --max-tokens $max_tokens \
    --temperature $temperature \
    --top-p $top_p \
    --top-k $top_k \
    --agent-max-history 3 \
    --agent-hist-use-actionable-text \
    --agent-use-thinking-model \
    --base-save-dir $save_dir \
    --n-repeats $repeats \
    --n-parallel $n_parallel \
    --n-samples $n_samples

echo ""
echo "OM2W AgentTrek success_rate: $save_dir/repeat_0/result.json"
