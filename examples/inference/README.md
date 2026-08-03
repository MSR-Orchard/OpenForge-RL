# Host proxy server

The sandboxes reach the recording proxy at
`OPFORGE_VLLM_PROXY_PUBLIC_IP:OPFORGE_VLLM_PROXY_PUBLIC_PORT`, so that address must be
reachable from the sandbox network. If your host cannot expose ports, relay the
proxy port through a machine with a public IP — recipes in
`examples/verl/README.md` (substitute the proxy port for 12691).

```bash
export OPFORGE_VLLM_PROXY_PUBLIC_IP=<public-host>   # sandboxes connect here
export OPFORGE_VLLM_PROXY_PUBLIC_PORT=30000
export OPFORGE_VLLM_PROXY_ENABLE_RESPONSES_TO_CHATCMPL=1 # (optional) enable /v1/responses to chat/completions bridge via LiteLLM
python openforgerl/proxy/vllm_proxy.py 10008
```

For example, exposing local port 10008 as 30000 on the relay via SSH:

```bash
ssh -i <your-key>.pem \
  -N -R 0.0.0.0:30000:127.0.0.1:10008 <user>@<public-host> \
  -o ServerAliveInterval=60 \
  -o ServerAliveCountMax=3 \
  -o TCPKeepAlive=yes
```

Then run
```bash
# starts its own proxy at 10008 and does the rollouts
bash examples/inference/run_claweval_codex_e2e.sh
```

# Online-Mind2Web (browser)

Three scripts, base Qwen3-VL-8B-Thinking, each configured in the block at the
top of the file (endpoints, env image, judge, `n_samples`/`n_parallel`). Run
them in this order:

```bash
# 1. host the policy model (NO --tool-call-parser / --reasoning-parser -- see the
#    script header; either one silently breaks <tool_call> parsing in the env)
CUDA_VISIBLE_DEVICES=0 bash examples/vllm/deploy_openforge-browser.sh

# 2. inference + in-env AgentTrek eval on the OM2W 300-task test set.
#    The run's own success_rate IS the score; no separate judge step.
#    (smoke test by lowering n_samples/n_parallel in the script header first)
bash examples/inference/run_browser_om2w.sh

# 3. RL training (MM-GRPO) from the same base model
bash examples/verl/train_browser_grpo_qwen3vl8b-megatron.sh
```

Offline re-scoring (optional for OM2W, required for WebVoyager; the WebVoyager
task jsonl path is set in the script header):

```bash
bash examples/inference/run_eval_browser.sh om2w       <RUN_DIR>
bash examples/inference/run_eval_browser.sh webvoyager <RUN_DIR>
```

Three judges, do not mix them up:

| where | reward-mode / judge | used by |
|---|---|---|
| inference, in-env | `agenttrek` (o4-mini, final frame) | the run's own `success_rate` |
| RL training, in-env | `openwebrl_actionhistory` (gpt-4.1, 3 shots + action history) | shaped reward baked into the parquet |
| offline re-score | AgentTrek / WebVoyager-official (gpt-4o) | `run_eval_browser.sh` |

Note: the inference script skips entirely if `result.json` already exists in the
save dir (`result.json found, skipping rollout`). Delete the save dir to force a
real re-run.

The previous per-checkpoint variants (kimi-SFT / RL step40 / step60 / step100,
WebVoyager runners, the standalone AgentTrek + WebVoyager scorers, and the local
reward-scan tooling) were moved to `tmp/examples/` -- same layout, untracked.