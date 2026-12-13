#!/bin/bash
set -euo pipefail
cd "$HOME/csc592-run"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
repo="${EDIT_REPO:-$HOME/csc592-benchmark}"
case "$1" in
  ROME|MEMIT) ;;
  *) exit 2 ;;
esac
venv/bin/python -u "$repo/experiments/run.py" --method "$1" --count "${2:-100}" --csqa --out "bench/$SLURM_JOB_ID/$1"
