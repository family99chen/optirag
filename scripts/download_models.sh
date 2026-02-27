#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MODELS_DIR="$PROJECT_DIR/models"

echo "=== Downloading Qwen3-8B ==="
hf download Qwen/Qwen3-8B \
    --local-dir "$MODELS_DIR/qwen3-8b"

echo "=== Downloading SigLIP-so400m-patch14-384 ==="
hf download google/siglip-so400m-patch14-384 \
    --local-dir "$MODELS_DIR/siglip-so400m"

echo "=== All models downloaded ==="
echo "Qwen3-8B          -> $MODELS_DIR/qwen3-8b"
echo "SigLIP-so400m     -> $MODELS_DIR/siglip-so400m"
