#!/usr/bin/env bash
# One TD-JEPA run (one suite, one seed) on one Berzelius A100.
# Submit, e.g. (choose the project account to bill with -A):
#   sbatch -A <account> --export=ALL,SUITE=dmc,SEED=0     scripts/slurm_train.sbatch
#   sbatch -A <account> --export=ALL,SUITE=ogbench,SEED=0 --time=12:00:00 scripts/slurm_train.sbatch
# Training resumes from runs/<run>/ckpt.pt if the job is restarted.
#SBATCH --job-name=tdjepa
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

PY=/proj/autonomous-ai/users/x_shage/miniconda/tdjepa/bin/python
DATA=/proj/autonomous-ai/users/x_shage/data
OUT=${OUT:-/proj/autonomous-ai/users/x_shage/tdjepa_runs/main}
SEED=${SEED:-0}
TAG=${TAG:-tdjepa}
# optional config overrides, e.g. SET="ortho_coef=0.1 lr_psi=1e-5"
EXTRA=(--tag "$TAG")
[[ -n "${SET:-}" ]] && EXTRA+=(--set $SET)
# optional extra train.py args, e.g. ARGS="--steps 1000000"
[[ -n "${ARGS:-}" ]] && EXTRA+=($ARGS)
export MUJOCO_GL=egl

nvidia-smi --query-gpu=name,memory.total --format=csv
case "${SUITE:?set SUITE=dmc|ogbench}" in
  dmc)
    $PY train.py --suite dmc --domain walker --data $DATA/exorl/walker/buffer \
      --seed "$SEED" --eval_every 200000 --out_dir "$OUT" "${EXTRA[@]}" ;;
  ogbench)
    $PY train.py --suite ogbench --ogbench_name antmaze-medium-navigate-v0 \
      --data $DATA/ogbench/antmaze-medium-navigate-v0.npz --seed "$SEED" --eval_every 100000 --out_dir "$OUT" "${EXTRA[@]}" ;;
esac
