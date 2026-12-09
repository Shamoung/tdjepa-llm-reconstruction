#!/usr/bin/env bash
# All OGBench seeds as parallel processes on ONE GPU.
# Reason: a single OGBench run (B=256, small MLPs) draws only ~80 W, and NSC terminates Berzelius jobs whose
# moving-average GPU power is < 90 W (raised to >= 100 W). Packing seeds raises GPU load without changing
# any hyperparameter, and uses a third of the GPU-hours. Each run resumes from its own ckpt.pt if present.
#   sbatch -A <account> scripts/slurm_ogbench_packed.sbatch
#SBATCH --job-name=tdjepa-ogb-packed
#SBATCH --gpus=1
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=/proj/autonomous-ai/users/x_shage/miniconda/tdjepa/bin/python
DATA=/proj/autonomous-ai/users/x_shage/data
OUT=${OUT:-/proj/autonomous-ai/users/x_shage/tdjepa_runs/main}
SEEDS=${SEEDS:-"0 1 2"}
export MUJOCO_GL=egl OMP_NUM_THREADS=8

nvidia-smi --query-gpu=name,memory.total --format=csv
# log GPU power/utilisation every 60 s for the record (jobgraph shows the same)
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw --format=csv -l 60 > "logs/gpu-power-$SLURM_JOB_ID.csv" &
MON=$!
pids=()
for s in $SEEDS; do
  $PY train.py --suite ogbench --ogbench_name antmaze-medium-navigate-v0 \
    --data $DATA/ogbench/antmaze-medium-navigate-v0.npz --seed "$s" --eval_every 100000 --out_dir "$OUT" \
    > "logs/ogb-packed-$SLURM_JOB_ID-s$s.out" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $MON
exit $rc
