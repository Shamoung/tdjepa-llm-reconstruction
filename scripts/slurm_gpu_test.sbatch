#!/usr/bin/env bash
#SBATCH --job-name=tdjepa-test
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/proj/autonomous-ai/users/x_shage/miniconda/tdjepa/bin/python
DATA=/proj/autonomous-ai/users/x_shage/data
OUT=/proj/autonomous-ai/users/x_shage/tdjepa_runs/gpu_test
export MUJOCO_GL=egl
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY tests/smoke_test.py
$PY train.py --suite ogbench --data $DATA/ogbench/antmaze-medium-navigate-v0.npz --steps 5000 \
  --log_every 1000 --val_every 2500 --eval_every 2500 --eval_episodes 1 --final_eval_episodes 2 --out_dir $OUT --tag test
$PY train.py --suite dmc --domain walker --data $DATA/exorl/walker/buffer --steps 5000 --n_inference 20000 \
  --log_every 1000 --val_every 2500 --eval_every 2500 --eval_episodes 1 --final_eval_episodes 2 --out_dir $OUT --tag test
nvidia-smi --query-gpu=memory.used --format=csv
