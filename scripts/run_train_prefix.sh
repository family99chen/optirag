#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

CONFIG="${1:-configs/train_prefix_config.yaml}"
RESUME="${2:-}"

echo "================================================"
echo "  PrefixOptiRAG Training (Method B)"
echo "  Project dir: $PROJECT_DIR"
echo "  Config:      $CONFIG"
echo "  Resume:      ${RESUME:-none}"
echo "================================================"

RESUME_ARG=""
if [ -n "$RESUME" ]; then
    RESUME_ARG="--resume $RESUME"
fi

python -u src/train_prefix/train.py \
    --config "$CONFIG" \
    $RESUME_ARG \
    2>&1 | tee -a "logs_prefix/train_$(date +%Y%m%d_%H%M%S).log"
