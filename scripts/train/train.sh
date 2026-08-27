#!/usr/bin/env bash
# Launch VoxCPM2 LoRA fine-tuning.
#
# Usage: ./train.sh <voxcpm_repo_dir> <config_path>

set -euo pipefail

REPO_DIR="${1:?Usage: $0 <voxcpm_repo_dir> <config_path>}"
CONFIG_PATH="${2:?}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$REPO_DIR"

python scripts/train_voxcpm_finetune.py --config_path "$CONFIG_PATH"
