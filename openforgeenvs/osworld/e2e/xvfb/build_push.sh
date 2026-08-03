#!/bin/bash
set -euo pipefail

###############################################################################
# Build and Push OSWorld Xvfb Env Docker Image to Azure Container Registry.
#
# Mirrors openforgeenvs/sokoban/build_push.sh. By default it builds the Yaru/Ubuntu
# flavored image from server/. Alternate variants:
#   SERVER_VARIANT=server_adwaita
#   SERVER_VARIANT=server_whitesur
###############################################################################

NO_PUSH=${NO_PUSH:-0}
SERVER_VARIANT=${SERVER_VARIANT:-server}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_CONTEXT="$SCRIPT_DIR/$SERVER_VARIANT"
DOCKERFILE="$BUILD_CONTEXT/Dockerfile.ubuntu"

if [ ! -d "$BUILD_CONTEXT" ]; then
    echo "Error: server variant directory does not exist: $BUILD_CONTEXT"
    echo "Valid options currently include: server, server_adwaita, server_whitesur"
    exit 1
fi

# Load Azure configuration if available
if [ -f "$PROJECT_ROOT/.azure-config" ]; then
    source "$PROJECT_ROOT/.azure-config"
    echo "Loaded configuration from .azure-config"
fi

# Check required variables
if [ -z "${ACR_NAME:-}" ]; then
    echo "Error: ACR_NAME is not set"
    echo "Either:"
    echo "  1. Run scripts/deploy_aks.sh first, or"
    echo "  2. Set ACR_NAME environment variable"
    echo ""
    echo "Example: export ACR_NAME=myacr"
    exit 1
fi

case "$SERVER_VARIANT" in
    server)
        DEFAULT_IMAGE_NAME="osworld-xvfb"
        ;;
    server_adwaita)
        DEFAULT_IMAGE_NAME="osworld-xvfb-adwaita"
        ;;
    server_whitesur)
        DEFAULT_IMAGE_NAME="osworld-xvfb-whitesur"
        ;;
    *)
        echo "Error: unsupported SERVER_VARIANT: $SERVER_VARIANT"
        echo "Valid options: server, server_adwaita, server_whitesur"
        exit 1
        ;;
esac

IMAGE_NAME="${IMAGE_NAME:-$DEFAULT_IMAGE_NAME}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
FULL_IMAGE="${ACR_NAME}.azurecr.io/${IMAGE_NAME}:${IMAGE_TAG}"

echo "============================================"
echo "Build and Push Docker Image"
echo "============================================"
echo "ACR:        $ACR_NAME"
echo "Image:      $FULL_IMAGE"
echo "Variant:    $SERVER_VARIANT"
echo "Dockerfile: $DOCKERFILE"
echo "Context:    $BUILD_CONTEXT"
echo "============================================"
echo ""

# Login to ACR
echo "Logging in to ACR..."
az acr login --name "$ACR_NAME"
echo "✓ Logged in to ACR"
echo ""

# Build image. Context is the selected server variant directory so the COPY
# lines in Dockerfile.ubuntu (main.py, entrypoint.sh, pyxcursor.py,
# requirements.txt) resolve.
# OSWORLD_VERSION is baked in at build time — override with e.g.:
#   OSWORLD_VERSION=main ./build_push.sh
OSWORLD_VERSION="${OSWORLD_VERSION:-e8ba8fd}"
OSWORLD_FONTS_URL="${OSWORLD_FONTS_URL:-https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/fonts_20250608_fixed.zip}"
echo "Building Docker image (OSWORLD_VERSION=$OSWORLD_VERSION)..."
docker build \
    --build-arg OSWORLD_VERSION="$OSWORLD_VERSION" \
    --build-arg OSWORLD_FONTS_URL="$OSWORLD_FONTS_URL" \
    -t "$FULL_IMAGE" \
    -f "$DOCKERFILE" "$BUILD_CONTEXT"
echo "✓ Image built: $FULL_IMAGE"
echo ""

if [ "$NO_PUSH" -eq 1 ]; then
    echo "NO_PUSH is set to 1, skipping image push."
    echo ""
    echo "============================================"
    echo "Build Complete!"
    echo "============================================"
    echo "Image: $FULL_IMAGE"
    echo "============================================"
    exit 0
fi

# Push image
echo "Pushing image to ACR..."
docker push "$FULL_IMAGE"
echo "✓ Image pushed to ACR"
echo ""

# Verify image
echo "Verifying image in ACR..."
az acr repository show \
    --name "$ACR_NAME" \
    --repository "$IMAGE_NAME" \
    --output table

echo ""
echo "============================================"
echo "Build Complete!"
echo "============================================"
echo "Image: $FULL_IMAGE"
echo "============================================"
