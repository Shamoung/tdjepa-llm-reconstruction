#!/usr/bin/env bash
#SBATCH --job-name=tdjepa-utiltest
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:25:00
#SBATCH --output=logs/slurm-%x-%j.out
cd "$SLURM_SUBMIT_DIR"
PY=/proj/autonomous-ai/users/x_shage/miniconda/tdjepa/bin/python
D=/proj/autonomous-ai/users/x_shage/data/ogbench/antmaze-medium-navigate-v0.npz
OUT=/proj/autonomous-ai/users/x_shage/tdjepa_runs/utiltest; rm -rf $OUT
export MUJOCO_GL=egl
run() { $PY train.py --suite ogbench --data $D --seed $1 --steps 200000 --log_every 2000 --val_every 100000 --eval_every 1000000 --ckpt_every 1000000 --out_dir $OUT --tag ut > /dev/null 2>&1 & }
run 0
sleep 90; echo "PHASE single"; nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits -l 3 -c 40
run 1; run 2
sleep 90; echo "PHASE triple"; nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits -l 3 -c 60
for s in 0 1 2; do echo "seed $s"; grep '"kind": "train"' $OUT/ut_ogbench_*_s$s/log.jsonl | tail -3 | cut -c1-90; done
kill $(jobs -p)
