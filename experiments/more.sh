#!/bin/bash
set -euo pipefail
cd "$HOME/csc592-run"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
repo="$HOME/csc592-editing"
out="bench/$SLURM_JOB_ID/$1"
mkdir -p "$out"
export SNAPSHOTS=$(mktemp -d)
cp validated7.json "$out/"
git -C "$repo" rev-parse HEAD >> "$out/revisions.txt"
venv/bin/python -u "$repo/experiments/mistral_more.py" "$1" "$out"
infer7/bin/python -u "$repo/experiments/mistral_eval.py" "$out" "$1"
rm -- "$SNAPSHOTS"/layer-*.safetensors
rmdir "$SNAPSHOTS"
