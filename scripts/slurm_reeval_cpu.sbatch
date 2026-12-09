#!/usr/bin/env bash
# Post-hoc test-time re-evaluation of all trained DMC walker models, on the CPU partition.
#SBATCH --job-name=tdjepa-reeval
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
cd "$SLURM_SUBMIT_DIR"
PY=/proj/autonomous-ai/users/x_shage/miniconda/tdjepa/bin/python
R=/proj/autonomous-ai/users/x_shage/tdjepa_runs
export MUJOCO_GL=egl OMP_NUM_THREADS=4
for d in $R/main/tdjepa_dmc_walker_s* $R/sweep/sweep_*; do
  $PY analysis/reevaluate.py $d --data /proj/autonomous-ai/users/x_shage/data/exorl/walker/buffer --out results/reeval --threads 4 &
done
wait
