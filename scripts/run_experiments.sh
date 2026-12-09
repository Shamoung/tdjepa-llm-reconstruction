#!/usr/bin/env bash
# Main experiments of the proposal: TD-JEPA, 3 seeds, one DMC domain + one OGBench domain,
# full paper budgets (Tab. 4): DMC 2M steps x B=1024, OGBench 1M steps x B=256.
#
# Usage: EXORL_DIR=/path/exorl/walker/rnd OGB_FILE=/path/antmaze-medium-navigate-v0.npz \
#        bash scripts/run_experiments.sh [dmc|ogbench|all]
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:-all}
SEEDS=${SEEDS:-"0 1 2"}

if [[ $WHAT == dmc || $WHAT == all ]]; then
  for s in $SEEDS; do
    python train.py --suite dmc --domain walker --data "${EXORL_DIR:?set EXORL_DIR}" --seed "$s" \
      --eval_every 200000 --out_dir runs
  done
fi
if [[ $WHAT == ogbench || $WHAT == all ]]; then
  for s in $SEEDS; do
    python train.py --suite ogbench --ogbench_name antmaze-medium-navigate-v0 --data "${OGB_FILE:?set OGB_FILE}" \
      --seed "$s" --eval_every 100000 --out_dir runs
  done
fi
python analysis/aggregate.py runs/tdjepa_dmc_walker_s* --out results/dmc_walker || true
python analysis/aggregate.py runs/tdjepa_ogbench_antmaze-medium-navigate-v0_s* --out results/ogbench_antmaze_mn || true
