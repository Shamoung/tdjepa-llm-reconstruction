# TD-JEPA: paper-only LLM reconstruction

A from-scratch PyTorch implementation of **TD-JEPA** (zero-shot RL via temporal-difference
joint-embedding predictive architectures). It was written by an LLM (Claude Code) using **only the paper
PDF and the project proposal**, without internet access and without the official repository. This is
Part 2 of the DL_adv course project.

* [RECONSTRUCTION_NOTES.md](RECONSTRUCTION_NOTES.md) covers how the code was produced, what the paper
  specifies, and a table of 23 ambiguities and how each was resolved. They are also flagged in the code
  with `AMBIGUITY` / `UNVERIFIED` comments.
* [results/RESULTS.md](results/RESULTS.md) has the full results, the hyperparameter sweep, failed runs,
  the compute log and the post-hoc diagnosis of the DMC gap.

## Headline results (3 seeds, full paper budgets)

| Benchmark | This reconstruction | Paper (Tab. 1) | |
|---|---|---|---|
| DMC walker, ExoRL RND (average return over stand/walk/run/flip) | 611.9 ± 43.6 | 785.2 ± 6.7 | not reproduced |
| OGBench antmaze-medium-navigate (success %) | 78.7 ± 5.7 | 70.4 ± 3.7 | reproduced |

The DMC gap of about 170 points survives a λ × lr_ψ sweep, changes at test time (inference-set size,
z projection, stochastic actor), and switching the TD-loss reduction from sum to mean. See
`results/RESULTS.md` §1 and §4.

## Layout

| Path | Content |
|---|---|
| `tdjepa/networks.py` | encoders, twin two-embedding predictors, Gaussian actor, flow BC + one-step actor (OGBench) |
| `tdjepa/agent.py` | Alg. 1: TD-JEPA losses, orthonormality regulariser, actor loss, EMA targets, z sampling and inference |
| `tdjepa/data.py` | ExoRL and OGBench dataset loaders |
| `tdjepa/envs.py` | DMC / OGBench tasks, reward relabelling, evaluation loops |
| `train.py` | Tab. 4 presets, training loop, validation, zero-shot evaluation, checkpoint/resume |
| `analysis/` | `aggregate.py` (mean ± bootstrap CI, learning curves), `reevaluate.py` (test-time diagnostics) |
| `scripts/` | experiment launcher and Slurm job scripts (Berzelius) |
| `tests/smoke_test.py` | synthetic-data shape and gradient test, no datasets or simulators needed |
| `results/` | aggregated scores, learning curves, re-evaluations, slides material (`results/LLM/`) |
| `logs/` | Slurm stdout and GPU-power logs of the reported runs |

## Setup

Tested with Python 3.10, torch 2.5.1 (CUDA 12.4), mujoco 3.2.7, dm_control 1.0.27, ogbench 1.2.2 and
gymnasium 1.4.0.

```bash
pip install torch mujoco dm_control ogbench gymnasium numpy matplotlib
```

Data:

* **DMC:** the ExoRL `walker/rnd` dataset (episode `.npz` files).
* **OGBench:** `antmaze-medium-navigate-v0` and its `-val` file, downloaded with
  `ogbench.download_datasets`.

## Usage

```bash
# Smoke test (CPU is fine)
python tests/smoke_test.py

# DMC walker, one seed (2M steps, about 10.5 h on an A100)
python train.py --suite dmc --domain walker --data /path/to/exorl/walker/rnd --seed 0

# OGBench antmaze-medium-navigate, one seed (1M steps, about 7.3 h on an A100)
python train.py --suite ogbench --ogbench_name antmaze-medium-navigate-v0 \
    --data /path/to/antmaze-medium-navigate-v0.npz --seed 0

# Config overrides, e.g. one sweep cell
python train.py --suite dmc ... --set ortho_coef=0.1 lr_psi=1e-5

# All main experiments (3 seeds × 2 suites) and aggregation
EXORL_DIR=/path/exorl/walker/rnd OGB_FILE=/path/antmaze-medium-navigate-v0.npz \
    bash scripts/run_experiments.sh all
```

Each run writes `log.jsonl`, its config and checkpoints to `runs/<tag>_<suite>_..._s<seed>/`. Use
`python analysis/aggregate.py runs/<prefix>_s* --out results/<name>` to aggregate seeds.
