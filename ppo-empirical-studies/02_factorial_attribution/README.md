# PPO: SB3 vs CleanRL — Implementation or Library?

2×2 factorial experiment plus a bridge arm, asking whether the SB3–CleanRL
gap comes from the **algorithmic details** or from the **software stack**.
It runs on **CartPole-v1** and **LunarLander-v3** with identical hyperparameters.

## 1. Question and design

| arm | code | algorithm spec | stack |
|---|---|---|---|
| `sb3_torch` | SB3 `PPO` | SB3 | SB3 + Torch |
| `cleanrl_torch` | `train_cleanrl_torch.py --mode cleanrl` | CleanRL | manual Torch |
| `cleanrl_sb3mode_torch` | `train_cleanrl_torch.py --mode sb3` | **SB3** | manual Torch (bridge) |
| `jax_sb3` | `train_jax_ppo.py --mode sb3` | SB3 | JAX + Optax |
| `jax_cleanrl` | `train_jax_ppo.py --mode cleanrl` | CleanRL | JAX + Optax |
| `jax_abl_*` (×4) | `train_jax_ppo.py --mode cleanrl --abl <delta>` | CleanRL + 1 SB3 delta | JAX + Optax (ablation) |

Ablation arms (§7): `novclip` (no value clipping), `noanneal` (constant LR),
`fullmse` (no 0.5 factor on the MSE), `tboot` (with timeout bootstrapping).

Planned contrasts: Q1 total gap; Q2/Q3 stack effect with the spec held fixed;
Q4 does the bridge close the gap? Q5 spec effect inside JAX;
Q6 Torch bridge vs JAX under the same spec (sanity check).

## 2. What is "the same" and what differs (see `specs.py`)

Identical: LR 2.5e-4, γ 0.99, λ 0.95, ε 0.2, N_STEPS 2048, batch 64,
epochs 4, ent 0.01, vf 0.5, grad-clip 0.5, Adam eps 1e-5, MLP [64,64]
Tanh with separate actor/critic backbones, ortho-init (hidden √2, heads 0.01/1.0),
advantage normalized per minibatch, n_envs=1, default seeds {0..4}, CPU.

Spec deltas (the only permitted algorithmic differences):
SB3 = no value clipping, constant LR, full MSE, timeout bootstrapping;
CleanRL = value clipping, LR with linear annealing, 0.5×MSE, no bootstrapping.
Everything documented and referenced in `specs.py`.

## 3. Rigor

Five or ten training seeds per (arm, env); deterministic evaluation over 100
episodes with fixed seeds; curves = mean ± SD across seeds; seed-paired
contrasts with 95% bootstrap (N=5000) + Cliff's delta; every run
saves a `meta.json` with the spec, hyperparameters and package versions.

## 4. How to run

Prerequisite: Python 3.10–3.11 with the packages from both requirements
files (this study's setup uses ONE interpreter with torch+sb3+jax installed
together; if you prefer to split them, `run_all.py --python-torch X --python-jax Y`
accepts two interpreters):

```bash
pip install -r requirements-torch.txt   # SB3 + Torch + Gymnasium
pip install -r requirements-jax.txt     # JAX + Optax
```

Notes for this repo on Windows:
- `sb3_shim.py` is loaded automatically and works around the
  `cv2/_ARRAY_API not found` bug (SB3 + NumPy 2) — no manual workaround needed.
- All training is on CPU and single-threaded per process
  (`torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`); throughput comes from
  running jobs in parallel, not from many threads.

Runs:

```bash
# smoke test (1 env, 1 seed, 1% of the budget; validates the pipeline)
python run_all.py --env CartPole-v1 --seeds 0 --timesteps-scale 0.01

# full experiment, sequential (50 runs; slow: ~1 day on a single CPU)
python run_all.py

# recommended: resume-safe parallel runner (skips jobs whose model already exists)
python run_full_background.py --workers 8                 # everything still missing
python run_full_background.py --workers 8 --env LunarLander-v3
python run_full_background.py --workers 8 --only jax_sb3,jax_cleanrl
python run_full_background.py --workers 8 --env LunarLander-v3 \
    --only jax_abl_novclip,jax_abl_noanneal,jax_abl_fullmse,jax_abl_tboot
python run_full_background.py --workers 8 --seeds 5,6,7,8,9  # extra seeds

# post-processing (evaluation + statistics + figures); this already runs at the
# end of run_all.py, but it can be re-run on its own:
python evaluate.py      # 100 deterministic episodes per model -> tables/
python analyze.py       # seed-paired bootstrap -> contrasts_*.md
python plot_results.py  # training curves + boxplots -> plots/
```

Costs measured on this hardware (i9-14900HX, CPU): SB3 ≈ 236s (CartPole) /
572s (LunarLander) per run; manual Torch ≈ 190–200s / 838s; JAX ≈ 500s /
740–1010s. Outputs: `results/models`, `results/curves`, `results/tables`,
`results/plots`, `results/meta`, `results/logs`.

## 5. Reading the results

If Q4/Q6 ≈ 0 and Q2/Q3 ≈ 0 but Q1/Q5 ≠ 0 → the difference is implementation-level.
If Q2/Q3 are large even with the spec held fixed → the stack/library carries weight.
The bridge (`cleanrl_sb3mode_torch`) is the crucial test: the same manual Torch
code as CleanRL, but wearing the SB3 spec.

## 6. Files

`config.py` hyperparameters; `specs.py` deltas; `variants.py` arms;
`train_*.py` training scripts; `jax_run_fast.py` (the default JAX backend of
`train_jax_ppo.py`: the entire update jitted per epoch via `lax.scan`; same
math as `jax_run.py`, which stays in the repo as a readable/legacy reference,
~3× slower); `sb3_shim.py` cv2/NumPy2 compatibility; `evaluate.py`,
`analyze*.py`, `plot_*.py` evaluation/statistics/figures; `run_all.py`
sequential orchestrator; `run_full_background.py` resume-safe parallel
runner (skips jobs whose model already exists).
Weights (`results/models/*`) are git-ignored and regenerable.

## 7. Reanalysis of historical runs

Each observation is the mean of 100 deterministic episodes for one training seed.
The CSV column `mean_diff` replaces `boot_mean_diff` with the observed paired mean.
Intervals are pointwise percentile intervals from 5,000 paired bootstrap resamples.
P-values use two-sided sign flips of the paired mean under independent, sign-symmetric
null differences. We include ties and enumerate all signs for up to 18 nonzero
pairs (all published tables). Larger samples use 100,000 draws with a plus-one
correction. Holm adjustment is separate for each environment, budget and table
(six main or eight ablation contrasts). Cliff's delta describes marginal ranks.
Intervals and adjusted tests can disagree, particularly at small sample sizes.

* [CartPole, 500k](results/tables/contrasts_CartPole-v1.md), five seeds.
  Q1 and Q3 tie exactly (p = 1). No contrast passes Holm at 5%.
* [LunarLander, 1M](results/tables/contrasts_LunarLander-v3.md), ten seeds.
  Only Q5 passes Holm. JAX SB3 minus JAX CleanRL is +50.17
  [25.48, 78.07], raw p = 0.00586, adjusted p = 0.03516.
  Inconclusive stack contrasts do not establish equivalence.
* [LunarLander ablations](results/tables/contrasts_ablation_LunarLander-v3.md),
  ten seeds. Removing clipping (+31.54) or annealing (+22.95) gives positive
  estimates versus CleanRL, but adjusted p = 0.1484 and 0.0879 respectively.
  Only fullmse and tboot versus JAX SB3 pass Holm, both below that reference.
* [CartPole, 50k](results_cartpole50k/tables/contrasts_CartPole-v1.md),
  ten seeds. Q5 changes direction (−79.90, adjusted p = 0.1172).
  No contrast passes Holm. This does not establish a reversal in the population.

Regenerate without training using `python analyze.py`, then
`PPO_RESULTS_DIR=results_cartpole50k python analyze.py --env CartPole-v1` in Bash.
The tables supersede the earlier bootstrap tail counts, which excluded zero ties.

## 8. Limitations / errata applied

- **Bug found and fixed in this study (errata)**: `terminal_observation`
  does not exist on a gymnasium single env, so the timeout bootstrap was
  *inactive* (dead branch) in the manual arms; and the 0.5 MSE factor was
  swallowed by the clipped branch. Both were fixed (bootstrap from the
  truncation observation, `vhalf` applied in both branches) and every arm
  with the manual SB3 spec + the relevant ablations were **retrained from
  scratch**; the numbers above already reflect the fix. The ablation shows the
  delta had an effect ≈ 0 on these envs (NS), so the Q2/Q4/Q6 conclusions held.
- **Known deviation, deliberately unfixed**: the shared `common.compute_gae`
  gates the bootstrap with `dones[t + 1]`, whereas SB3 and CleanRL gate it with
  `dones[t]`. Each episode boundary is therefore shifted one step, so the step
  that ends an episode bootstraps from the first observation of the next one.
  Both manual arms (Torch and JAX) call this same function, so the comparison
  between them is internally consistent, but neither is faithful to SB3's GAE
  and this is a confound in any manual-vs-SB3 delta. Fixing the index changes
  the algorithm, so it takes a retrain of the manual arms, not an edit.
  *Measured, not assumed*: an A/B probe on `cleanrl_torch` CartPole-v1, 15
  paired seeds at a 50k-step budget on the same interpreter and library
  versions as the runs above, gives 323.3 ± 73.5 with the committed index
  against 302.8 ± 48.8 with `dones[t]`. Paired mean -20.5 (SE 23.5),
  t = -0.87, p = 0.397 (Wilcoxon p = 0.454, Levene p = 0.210), 95% CI
  [-70.8, +29.8]. No detectable effect on CartPole; the useful output is the
  bound, since any true mean shift is under ~22% of the arm's own score there.
  The same probe on LunarLander-v3, extended to 41 paired seeds with every policy
  scored over 200 deterministic episodes, **does** resolve: 85.3 ± 27.8 for the
  committed index against 64.1 ± 48.2 for `dones[t]`, paired -21.1, 95% CI
  [-36.9, -5.4], p = 0.0098 (Wilcoxon p = 0.022), and Levene p = 0.0025 on the
  spread. It replicates in an independent block of 26 seeds run separately
  (-18.8, p = 0.041), so it is not a batch artifact. The off-by-one therefore made
  the manual arms score ~25% *better* and more consistently than a textbook GAE
  would have on this environment - which does not make it correct, but does mean
  every manual-vs-SB3 contrast above carries it as a confound. Correcting the index
  would lower the manual arms' reported LunarLander scores by about a quarter and
  widen their spread, so it is measured and documented rather than silently fixed:
  the ~17.6 h retrain is a research decision, not a cleanup.
  Driver, statistics and raw per-episode data: `probe_gae/`.
