#!/bin/bash
set -euo pipefail

NO_PUSH=${NO_PUSH:-0}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

if [ -f "$PROJECT_ROOT/.azure-config" ]; then
    source "$PROJECT_ROOT/.azure-config"
    echo "Loaded configuration from .azure-config"
fi

if [ -z "${ACR_NAME:-}" ]; then
    echo "Error: ACR_NAME is not set"
    echo "Either set ACR_NAME or run scripts/deploy_aks.sh first"
    exit 1
fi

IMAGE_NAME="onlinem2w-molmo-env"
IMAGE_TAG="${IMAGE_TAG:-latest}"
FULL_IMAGE="${ACR_NAME}.azurecr.io/${IMAGE_NAME}:${IMAGE_TAG}"

echo "============================================"
echo "Build and Push OnlineMind2Web (Molmo) Env Image"
echo "============================================"
echo "ACR: $ACR_NAME"
echo "Image: $FULL_IMAGE"
echo "============================================"

if [ "$NO_PUSH" -ne 1 ]; then
    az acr login --name "$ACR_NAME"
fi

docker build -t "$FULL_IMAGE" -f "$SCRIPT_DIR/Dockerfile" "$PROJECT_ROOT"

if [ "$NO_PUSH" -eq 1 ]; then
    echo "NO_PUSH=1, build only: $FULL_IMAGE"
    exit 0
fi

docker push "$FULL_IMAGE"
az acr repository show --name "$ACR_NAME" --repository "$IMAGE_NAME" --output table

echo "Done: $FULL_IMAGE"
