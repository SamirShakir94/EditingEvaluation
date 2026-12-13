#!/bin/bash
set -euo pipefail
cd "$HOME/csc592-run"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
repo="$HOME/csc592-editing"
run() {
    venv/bin/python -u "$repo/experiments/run.py" --order "$1" --count "$2" --out "runs/$SLURM_JOB_ID/$1"
}
case "$1" in
  smoke) run original 1 ;;
  baseline) run original 100 ;;
  extension) for label in reverse shuffle42 shuffle123 shuffle456; do run "$label" 50; done ;;
  *) exit 2 ;;
esac
