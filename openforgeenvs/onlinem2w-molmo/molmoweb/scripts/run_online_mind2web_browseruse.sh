#!/usr/bin/env bash
set -euo pipefail

# Reproduce official MolmoWeb-4B on Online-Mind2Web, driving browseruse cloud browsers
# (the same browser backend as our qwen/kimi pipeline) instead of browserbase/local Playwright.
#
# Runs molmo's NATIVE recipe 100% intact: molmo_web_think prompt, percentage [0,100] coords,
# FastAPI /predict, max_past_steps=10, temp 0.7 / top_p 0.8, max_steps 30, 300 tasks.
# Then judges with webjudge_online_mind2web (o4-mini).
#
# Prereqs: host the model first (scripts/host_molmoweb_4b.sh), and export:
#   BROWSERUSE_API_KEY   browser-use Cloud key (reuse the repo's existing key)
#   OPENAI_API_KEY       for the o4-mini judge
#
# Usage:
#   bash scripts/run_online_mind2web_browseruse.sh
#   NUM_WORKERS=8 RESULTS_DIR=./results/foo bash scripts/run_online_mind2web_browseruse.sh
#   SUBSET=range_0_2 bash scripts/run_online_mind2web_browseruse.sh   # 2-task smoke test

cd "$(dirname "$0")/.."   # molmoweb root

ENDPOINT="${ENDPOINT:-http://127.0.0.1:8001}"
RESULTS_DIR="${RESULTS_DIR:-./results/om2w_molmoweb_4b_browseruse}"
NUM_WORKERS="${NUM_WORKERS:-5}"
MAX_STEPS="${MAX_STEPS:-30}"
MAX_PAST_STEPS="${MAX_PAST_STEPS:-10}"
SUBSET="${SUBSET:-full}"

: "${BROWSERUSE_API_KEY:?set BROWSERUSE_API_KEY (browser-use Cloud key)}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY (o4-mini judge)}"

# 1) Run rollouts through browseruse cloud browsers.
uv run python -m benchmarks.benchmarks run \
    --benchmark online_mind2web \
    --agent_type molmoweb \
    --inference_mode fastapi \
    --endpoint_or_checkpoint "$ENDPOINT" \
    --env_type browseruse \
    --results_dir "$RESULTS_DIR" \
    --subset "$SUBSET" \
    --max_steps "$MAX_STEPS" \
    --max_past_steps "$MAX_PAST_STEPS" \
    --max_past_images 0 \
    --sampling_temperature 0.7 \
    --sampling_top_p 0.8 \
    --num_workers "$NUM_WORKERS"

# 2) Judge with o4-mini (webjudge_online_mind2web).
uv run python -m benchmarks.benchmarks judge \
    --benchmark online_mind2web \
    --results_dir "$RESULTS_DIR" \
    --judge_type webjudge_online_mind2web \
    --num_workers "$NUM_WORKERS"
