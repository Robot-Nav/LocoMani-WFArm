#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$PROJECT_ROOT"
if [[ -n "${WF_ISAAC_SETUP:-}" ]]; then
    source "$WF_ISAAC_SETUP"
fi
export PYTHONPATH="$PROJECT_ROOT/source/LocoMani-WFArm:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec "${WF_TRAIN_PYTHON:-python}" experiments/rough/train.py \
    --workspace90 --num-envs 512 --iterations 6000 --headless "$@"
