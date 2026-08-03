#!/usr/bin/env bash
set -euo pipefail

# Host MolmoWeb-4B for faithful Online-Mind2Web reproduction.
#
# Serves the official MolmoWeb FastAPI model server on http://127.0.0.1:$PORT/predict.
# Defaults to the NATIVE (OLMo2) backend, which the model card marks as "exact outputs".
#
# Usage:
#   bash scripts/host_molmoweb_4b.sh                 # native, MolmoWeb-4B-Native, port 8001
#   PORT=8002 bash scripts/host_molmoweb_4b.sh       # custom port
#   PREDICTOR_TYPE=hf CKPT=allenai/MolmoWeb-4B \
#       bash scripts/host_molmoweb_4b.sh             # transformers (hf) backend fallback
#
# Generation params (temperature 0.7 / top_p 0.8) match the official eval recipe.

cd "$(dirname "$0")/.."   # molmoweb root (where the uv project + agent/ package live)

export CKPT="${CKPT:-allenai/MolmoWeb-4B-Native}"   # hf backend: allenai/MolmoWeb-4B
export PREDICTOR_TYPE="${PREDICTOR_TYPE:-native}"   # native | hf
export NUM_PREDICTORS="${NUM_PREDICTORS:-1}"
export TEMPERATURE="${TEMPERATURE:-0.7}"
export TOP_P="${TOP_P:-0.8}"

bash scripts/start_server.sh "$CKPT" "${PORT:-8001}"
