#!/bin/bash
set -euo pipefail
cd "$HOME/csc592-run"
export HF_HUB_OFFLINE=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
repo="$HOME/csc592-editing"
out="bench/${1:-$SLURM_JOB_ID}/mistral"
mkdir -p "$out"
cp validated7.json "$out/"
git -C "$repo" rev-parse HEAD >> "$out/revisions.txt"
if [[ ! -s "$out/qa-0.csv" ]]; then
    infer7/bin/python -u "$repo/experiments/mistral_eval.py" "$out" 0
fi
last=100
mode=edited
if [[ "${EASY_SPLIT:-0}" == 1 ]]; then
    last=50
    mode=50
fi
if [[ ! -s "$out/layer-$last.safetensors" ]]; then
    venv/bin/python -u "$repo/experiments/mistral_edit.py" "$out"
fi
infer7/bin/python -u "$repo/experiments/mistral_eval.py" "$out" "$mode"
