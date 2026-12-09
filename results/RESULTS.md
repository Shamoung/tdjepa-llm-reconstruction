# Results: paper-only TD-JEPA reconstruction

All runs used Berzelius A100s (account `berzelius-2026-280`), the code in this directory and the Tab. 4
presets unless stated otherwise. The raw logs are in `/proj/autonomous-ai/users/x_shage/tdjepa_runs/`
(`main/`, `sweep/`, `failed_cancelled_low_power/`) and the Slurm logs are in `logs/`. Aggregates come from
`analysis/aggregate.py` (`results/*/summary.json`, `results/*/learning_curves.png`).

Notation: "± x" is the standard error over seeds, matching the paper's Tab. 1. The CI is a 95% bootstrap
over seeds. With only 3 seeds, both are rough.

## Headline comparison with the paper (Tab. 1, proprioceptive)

| | This reconstruction (3 seeds) | Paper TD-JEPA | Ratio |
|---|---|---|---|
| DMC walker (avg return over 4 tasks) | **611.9 ± 43.6** | 785.2 ± 6.7 (5 seeds) | 0.78 |
| OGBench antmaze-medium-navigate (success %) | **78.7 ± 5.7** | 70.40 ± 3.72 (10 seeds) | 1.12 |

* **OGBench: reproduced.** The result is slightly above the paper (+8.3 points, about 1.2 combined SEs), so
  it is statistically consistent with the paper.
* **DMC walker: not reproduced.** The result is 173 points below the paper and below every method in Tab. 1.
  The hyperparameter sweep below does not close the gap.

## 1. DMC walker (ExoRL RND), 2M steps, 3 seeds, 20 episodes per task

Default configuration (λ = 1, task-encoder learning rate 1e-4):

| Task | Seed 0 | Seed 1 | Seed 2 | Mean ± SE | 95% CI |
|---|---|---|---|---|---|
| stand | 952.2 | 878.1 | 820.2 | 883.5 ± 38.2 | [820, 952] |
| walk | 886.4 | 576.6 | 670.0 | 711.0 ± 91.8 | [577, 886] |
| run | 374.4 | 278.1 | 299.6 | 317.4 ± 29.2 | [278, 374] |
| flip* | 577.4 | 489.1 | 540.8 | 535.8 ± 25.6 | [489, 577] |
| **average** | 697.6 | 555.5 | 582.6 | **611.9 ± 43.6** | [555, 698] |

\* The flip reward was reconstructed from memory of URLB and is unverified (ambiguity #20).

### Hyperparameter sweep (the paper's DMC grid, partially)

The paper picks the best of λ ∈ {0.01, 0.1, 1} × task-encoder learning rate ∈ {1e-4, 1e-5} per domain and
does not report which configuration won. We ran 4 of the 6 cells, each with 3 seeds:

| λ | lr ψ | stand | walk | run | flip* | **avg ± SE** | per-seed avg |
|---|---|---|---|---|---|---|---|
| 1 | 1e-4 (default) | 883.5 | 711.0 | 317.4 | 535.8 | **611.9 ± 43.6** | 697.6 / 555.5 / 582.6 |
| 0.1 | 1e-4 | 824.2 | 693.7 | 281.7 | 572.3 | **593.0 ± 39.2** | 629.0 / 635.3 / 514.6 |
| 0.01 | 1e-4 | 856.4 | 710.1 | 285.8 | 574.4 | **606.7 ± 20.5** | 629.6 / 624.6 / 565.8 |
| 1 | 1e-5 | 875.5 | 741.4 | 311.6 | 525.1 | **613.4 ± 12.7** | 588.2 / 629.1 / 623.0 |

* **All four configurations land in a narrow band (593–613), well within each other's error bars.**
  Choosing the best one with the paper's protocol (λ = 1, learning rate 1e-5: 613.4) leaves the gap to the
  paper at 172 points. Hyperparameter selection within this grid therefore does not explain the gap.
* The lower task-encoder learning rate mainly reduces seed variance (SE 12.7 vs 43.6), not the mean.
* Caveat: the paper selects the best configuration using the same test returns it reports, which biases its
  number upward. With a spread of about 20 points across configurations, that bias is small compared with the
  gap of about 170.

### Comparison with all methods in the paper (DMC walker, Tab. 1)

| Method | Walker |
|---|---|
| **TD-JEPA, this reconstruction** | **611.9 ± 43.6** (best sweep configuration: 613.4 ± 12.7) |
| FB | 811.5 ± 5.9 |
| HILP | 796.4 ± 7.7 |
| BYOL-γ* | 786.1 ± 9.6 |
| TD-JEPA (paper) | 785.2 ± 6.7 |
| Laplacian | 769.7 ± 4.7 |
| BYOL* | 746.8 ± 11.0 |
| ICVF* | 727.0 ± 16.2 |
| RLDP | 723.9 ± 18.3 |

There is no sign of overfitting: validation and training TD losses on the held-out 5% of episodes stay
within about 10% of each other. Learning curves are in `dmc_walker/learning_curves.png`.

### Remaining candidate explanations for the DMC gap (untested)

1. **Loss reduction** (ambiguity #1). Summing the TD loss over latent dimensions (Alg. 1) instead of averaging
   (Listing 1) rescales the TD loss relative to the regulariser by a factor of 50–256. The λ sweep covers part
   of that range only indirectly.
2. **z_r handling at test time** (#9, #10): projecting z_r onto the sphere, and the size of the inference set
   (100k states).
3. **Actor and architecture details** (#5–#8): actor noise and squashing, how embeddings are combined, and how
   twin predictors are trained.
4. **Data:** the paper does not state which ExoRL dataset or how many transitions it used; we used RND with
   all 10M transitions minus a 5% validation split.

Because the OGBench result reproduces with the same core losses, the DMC-specific parts (Gaussian actor
acting on φ, a shallow state encoder, reward relabelling, the flip task) are the most suspicious.

## 2. OGBench antmaze-medium-navigate, 1M steps, 3 seeds, 10 episodes per task

| Task | Seed 0 | Seed 1 | Seed 2 | Mean ± SE |
|---|---|---|---|---|
| 1 | 0.9 | 0.8 | 0.9 | 0.87 ± 0.03 |
| 2 | 0.9 | 0.8 | 1.0 | 0.90 ± 0.06 |
| 3 | 0.9 | 0.6 | 0.2 | 0.57 ± 0.20 |
| 4 | 0.9 | 0.9 | 0.5 | 0.77 ± 0.13 |
| 5 | 0.9 | 0.6 | 1.0 | 0.83 ± 0.12 |
| **average** | 0.90 | 0.74 | 0.72 | **0.787 ± 0.057** (95% CI [0.72, 0.90]) |

Comparison with Tab. 1 (OGBench, proprioceptive, antmaze-mn, success %):

| Method | antmaze-mn |
|---|---|
| **TD-JEPA, this reconstruction** | **78.7 ± 5.7** |
| HILP | 83.6 ± 2.6 |
| ICVF* | 79.8 ± 2.6 |
| RLDP | 74.6 ± 4.2 |
| FB | 73.0 ± 2.7 |
| TD-JEPA (paper) | 70.4 ± 3.7 |
| BYOL* | 58.4 ± 2.0 |
| BYOL-γ* | 51.4 ± 1.6 |
| Laplacian | 50.0 ± 4.9 |

Learning curves (average success every 100k steps; intermediate evaluations use 2 episodes per task, so they
are noisy):

| Step (k) | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| seed 0 | 0.2 | 0.7 | 0.8 | 0.9 | 1.0 | 0.9 | 0.6 | 0.9 | 0.9 | 0.90 |
| seed 1 | 0.5 | 0.6 | 0.6 | 0.6 | 0.7 | 0.8 | 0.9 | 0.7 | 0.8 | 0.74 |
| seed 2 | 0.4 | 0.4 | 0.5 | 0.6 | 0.6 | 0.8 | 0.7 | 0.7 | 0.6 | 0.72 |

Observation: on OGBench's own validation file, the TD losses at the end of training are 1.6–2.8× the training
losses (e.g. seed 2: val/train td_φ 1866/676), and the gap widens during training. DMC shows no such gap. The
OGBench dataset has 1M transitions, against 9.5M for DMC, so the predictors overfit somewhat. This did not
prevent good zero-shot performance.

## 3. Failed runs and compute log

| Attempt | What happened | Outcome |
|---|---|---|
| OGBench, 1 seed per GPU (jobs 18480630/32/34) | terminated by NSC after ~65 min | **Low GPU power** (~80 W < 90 W policy limit); archived in `failed_cancelled_low_power/` |
| OGBench resume from 100k (jobs 18485298–300) | same, terminated at about 232k steps | NSC email: 78–84 W < 90 W |
| **OGBench, 3 seeds packed on one GPU (job 18488144)** | **completed in 7 h 57 min**, 130 W average (minimum 107 W), 99% utilisation | **Reported above.** Started from scratch, not from the checkpoints, for clean provenance |

Packing seeds changes no hyperparameter; each process trains independently. Per-process throughput was 35
updates/s (38 alone).

GPU-hours actually used for the reported results: DMC main about 31.5, DMC sweep about 94, OGBench about 8
(packed), plus about 6.6 for the cancelled OGBench attempts and about 0.3 for tests.

## 4. Post-hoc diagnosis of the DMC gap (not part of the paper-only reconstruction)

These experiments came after the reconstruction and are diagnostics. They do not change the numbers reported
above.

### 4a. Test-time variants (eval only, no retraining) — `analysis/reevaluate.py`, job 18497099

We re-evaluated all 12 trained DMC models on CPU with 20 episodes per task. All variants use the same
environment seeds, so the comparison between variants is paired.

| Configuration | baseline (100k inference states, projected z, deterministic actor) | no projection | 1M inference states | stochastic actor |
|---|---|---|---|---|
| λ 1, lr ψ 1e-4 (default) | 603.9 ± 46.0 | 210.0 ± 50.3 | 608.6 ± 46.8 | 595.6 ± 46.1 |
| λ 0.1 | 593.5 ± 41.2 | 215.5 ± 67.3 | 590.5 ± 38.4 | 578.6 ± 37.6 |
| λ 0.01 | 607.9 ± 23.8 | 268.2 ± 2.2 | 611.5 ± 19.5 | 598.4 ± 20.8 |
| λ 1, lr ψ 1e-5 | 610.6 ± 10.8 | 228.2 ± 43.0 | 603.5 ± 8.1 | 595.1 ± 4.9 |

* The baseline reproduces the reported scores to within evaluation noise (the evaluation seeds differ).
* **Test-time choices do not explain the gap.**
  * A 10× larger inference set changes the score by less than 8 points.
  * A stochastic actor costs about 10 points.
* **Without projection, performance collapses** (about 210–270). The raw least-squares z_r has norm 0.3–0.4,
  against √50 ≈ 7.07 on the sphere where z is sampled during training. Projection (our resolution of ambiguity
  #9) is therefore necessary, not a source of the gap.

### 4b. TD-loss reduction: mean instead of sum (screening, seed 0, 1M steps) — jobs 18497100/01

`--set td_reduction=mean` averages the TD error over latent dimensions, as in Listing 1, instead of summing as
in Alg. 1. Each run took 5 h 15 min.

Average return. Steps 200k–800k use 5 episodes per task; the mean runs at 1M use 20:

| Run | 200k | 400k | 600k | 800k | 1M |
|---|---|---|---|---|---|
| mean, λ 1 | 345 | 401 | 468 | 511 | **583** |
| mean, λ 0.1 | 398 | 491 | 529 | 546 | **472** |
| sum, λ 1 (default), seeds 0/1/2 at 1M | | | | | 549 / 514 / 557 |
| sum, λ 0.1, seeds 0/1/2 at 1M | | | | | 609 / 667 / 603 |

* With λ 1, the mean reduction learns more slowly. At 1M steps it ends inside the range of the summed-loss runs,
  not above it. With λ 0.1 it is worse.
* **No sign that the reduction closes the 170-point gap.** We did not launch full 3-seed runs at 2M steps
  (about 31 GPU-h each).
