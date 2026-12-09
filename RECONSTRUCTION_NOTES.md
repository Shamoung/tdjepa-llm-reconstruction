# TD-JEPA: paper-only LLM reconstruction (Part 2 of the project)

This is an implementation of TD-JEPA written by an LLM (Claude Code) from **only** the paper PDF
(main text + appendix) and the project proposal. No internet access was used, and the official
repository was not consulted. Where the paper is silent, the gap was filled from the model's general
background knowledge (DMC, ExoRL, OGBench, FB, FQL conventions). Every such gap is flagged with an
`AMBIGUITY` or `UNVERIFIED` comment in the code and listed below.

## Status (honest)

* The code was first written blind: the shell sandbox failed during the session, so nothing could be
  inspected or run.
* Once the shell worked again (2026-11-25, Berzelius login node, CPU only, torch 2.5.1 from the `123D` env):
  * `tests/smoke_test.py` **passed** for both presets: finite losses, EMA targets move, encoder norm √d,
    z inference and acting work.
  * The ExoRL and OGBench loaders **passed** on synthetic files in the assumed formats: action alignment,
    next-state indexing and trajectory boundaries are correct.
* **Setup** (done after the code was written, with the user's permission to use the internet for data and
  packages only; the official TD-JEPA repo was still not accessed):
  * Env `/proj/autonomous-ai/users/x_shage/miniconda/tdjepa`: Python 3.10, torch 2.5.1+cu124, mujoco 3.2.7,
    dm_control 1.0.27, ogbench 1.2.2, gymnasium 1.4.0.
  * Data in `/proj/autonomous-ai/users/x_shage/data/`: OGBench `antmaze-medium-navigate-v0` (+ `-val`), via
    `ogbench.download_datasets`; ExoRL `walker/rnd` (10k episodes), from the public ExoRL release.
* **Assumptions checked against the real data and simulators:**
  * The ExoRL format matches: `action[0]` is a dummy, and physics has 18 dims.
  * Observations rebuilt from stored physics states match the dataset observations (max error 4e-7).
  * Relabelled `stand` rewards correlate 1.0 with the reward stored in the ExoRL files.
  * OGBench: xy = `obs[:2]`, ant goal tolerance = 0.5 (from `locomaze/maze.py`), the −1/0 reward convention,
    termination at the goal, and 1000-step episodes all hold. The goals from `info['goal']` match the env's goals.
  * Walker `flip` is still **UNVERIFIED** (no reference available).
* **GPU test** (A100-40GB, 5k steps per suite): no errors. Throughput is about 53 updates/s (DMC, B = 1024)
  and about 38 updates/s (OGBench, B = 256). Expected wall-clock is about 10.5 h per DMC seed and about
  7.3 h per OGBench seed. The paper's Tab. 2 throughput (V100) is 52 and 132 updates/s respectively. The OGBench
  gap is most likely the 10-step flow sampling done in every update; this has not been optimised.
* **Main runs** (3 seeds × 2 suites, full paper budgets) were submitted on 2026-11-25 as jobs 18480629–18480634;
  their outputs go to `/proj/autonomous-ai/users/x_shage/tdjepa_runs/main/`.

## Layout

| File | Content |
|---|---|
| `tdjepa/networks.py` | encoders, two-embedding predictors (twins), Gaussian actor, flow BC + one-step actor (OGBench) |
| `tdjepa/agent.py` | Alg. 1: TD-JEPA losses, orthonormality regulariser, actor loss, EMA targets, z sampling, z inference |
| `tdjepa/data.py` | ExoRL episode loader (episode-level train/val split), OGBench loader (official train/val files) |
| `tdjepa/envs.py` | DMC tasks + reward relabelling from physics, walker-flip, OGBench navigation tasks + reward relabelling, eval loops |
| `train.py` | presets from Tab. 4, training loop, validation losses, periodic + final zero-shot evaluation, checkpoint/resume, JSONL logs |
| `analysis/aggregate.py` | mean ± 95% bootstrap CI over seeds, learning curves |
| `scripts/run_experiments.sh` | 3 seeds × {DMC walker, OGBench antmaze-medium-navigate} with full paper budgets |

## What the paper specifies (and is implemented as stated)

* Losses: TD-JEPA for (φ, T_φ, ψ) and (ψ, T_ψ, φ), with a′ ~ π(φ⁻(s′), z) and target networks (Alg. 1, Eq. 9).
* Orthonormality regulariser L_REG (Alg. 1); λ = 1 by default.
* Actor loss −T_φ(φ(s), â, z)ᵀz, with φ detached (Alg. 1, Listing 1).
* EMA target networks for φ, T_φ, ψ, T_ψ (Alg. 1); τ = 0.001 (DMC) and 0.005 (OGBench).
* Twin predictors; targets and values use the mean of the two (App. E.4).
* z ~ ψ(random dataset state) with p_goal = 0.5, otherwise uniform on the hypersphere (App. E.4).
* Zero-shot inference z_r = E[ψψᵀ]⁻¹E[ψr] (Sec. 3.3).
* Architectures and hyperparameters from Tab. 4 / Fig. 9 / App. E.3: depths, widths, d_φ = 256,
  d_ψ = 50, γ, steps, batch size, learning rate 1e-4, Adam.
* OGBench offline correction (App. E.6): flow BC model, one-step noise-conditioned policy acting on raw
  states, 10 Euler steps, BC term normalised by mean |Q| and scaled by α = 0.3 (navigation).
* Evaluation: 20 episodes per task (DMC), 10 (OGBench); OGBench tasks are defined by rewards, which are
  shifted by +1 during inference.

## Ambiguities and missing specifications in the paper

| # | Topic | What the paper says | Choice made here |
|---|---|---|---|
| 1 | Loss reduction | Alg. 1 uses ‖·‖² (sum over dims); Listing 1 uses `mse` | sum over dims (Alg. 1). This changes the effective λ by a factor of d |
| 2 | Optimiser structure | Alg. 1 has 3 separate updates; Listing 1 has 1 optimiser over the summed loss (actor gradients would reach T_φ) | separate optimisers; the actor loss updates only π |
| 3 | Actor-loss sign | Listing 1 has no minus sign | minus sign (Alg. 1); Listing 1 is likely a typo |
| 4 | L2-normalisation radius | "L2-normalized output" | radius √d (consistent with identity covariance) |
| 5 | Embedding combination (Fig. 9) | unlabeled join symbol | concatenation |
| 6 | Meaning of "hidden layers" for predictors/actor | number only | 2 embedding layers + (n − 2) trunk layers (minimum 1) |
| 7 | Twin heads in the loss | "mean of twin networks" for targets/values | each head regresses the shared mean target; head losses are summed |
| 8 | Gaussian actor details | fixed std 0.2 | tanh mean, noise clipped at 0.3, actions clamped to [−1, 1]; deterministic mean at eval |
| 9 | z_r normalisation at test time | not stated | projected to the √d sphere (where policies were trained) |
| 10 | Inference dataset size / source | "inference dataset of rewarded samples" | DMC: 100k random training states; OGBench: all training states |
| 11 | z for goal sampling | "representations of random uniform states" | online ψ, no gradient, independent batch of dataset states |
| 12 | ψ learning rate | swept over {1e-4, 1e-5}, best value per domain not reported | 1e-4 (override with `--set lr_psi=1e-5`) |
| 13 | λ | swept (DMC {0.01, 0.1, 1}; OGBench nav {0.1, 1}), selected values not reported | 1.0 (Tab. 4 "default") |
| 14 | Which ExoRL dataset (RND, APS, …) and how many transitions | not stated | user-provided path; all episodes by default |
| 15 | Terminal handling in the TD target | no done-mask in Alg. 1 | no masking (DMC has no terminals; OGBench terminals only mark trajectory ends) |
| 16 | Flow/one-step policy architecture | "hyperparameters described for π" | MLP on [s, a_t, t]; two-embedding one-step actor on [s, z], [s, ε] |
| 17 | FQL loss form | "BC term normalized by mean abs Q, scaled by α" | −Q̄ + α·mean\|Q\|·‖μ(s,z,ε) − flow(s,ε)‖² |
| 18 | Noise at OGBench evaluation | not stated | ε sampled |
| 19 | OGBench reward definition | "+1 shift", goal-reaching | r(s) = 1[‖xy(s) − xy_goal‖ ≤ 0.5]; tolerance **UNVERIFIED** |
| 20 | DMC custom tasks (walker flip; cheetah/quadruped/maze tasks) | only task names | walker flip reconstructed from memory of URLB (**UNVERIFIED**); other custom tasks not implemented |
| 21 | Score normalisation | "often normalize returns by 1000" | raw returns logged (divide by 1000 to normalise) |
| 22 | Inference reward shift in DMC | "+1 shift" stated under OGBench text | applied to OGBench only |
| 23 | Data formats / transition alignment (ExoRL a[t+1]) | not covered | from background knowledge (**UNVERIFIED**) |

## Checklist for comparison against the official code (after reconstruction)

Architecture (rows 4–8, 16), loss reduction (1), optimiser coupling (2), twin handling (7), z sampling
and normalisation (9, 11), inference set (10), selected λ / lr_ψ per domain (12–13), FQL details (17–18),
the reward definitions in OGBench (19) and walker-flip (20).

## Condensed prompt log

1. *User:* "Implement TD-JEPA based only on the description in TD_JEPA.pdf. Implement assignment 2 of the
   proposal (paper-only LLM reconstruction): follow the instructions in (2), but the experiments to run
   are those described in (1). You are not allowed to use the internet or clone the official repo."
   Attached: the paper PDF and the proposal PDF.
2. The LLM tried to inspect the environment. Bash was unavailable because of a sandbox error, so the LLM
   wrote the code blind and documented the gap (this file).
