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
export PPO_RESULTS_DIR="$PWD/runtime/smoke"
# smoke test (1 env, 1 seed, 1% of the budget; validates the pipeline)
python run_all.py --env CartPole-v1 --seeds 0 --timesteps-scale 0.01

export PPO_RESULTS_DIR="$PWD/runtime/full"
# full experiment, sequential (9 variants × 2 environments × 5 seeds)
python run_all.py

# recommended: parallel runner (skip matching saved models and metadata)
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

### Canonical GAE replication

Set `PPO_GAE_MODE=canonical` before training, evaluation **and** analysis.
The runner then appends `canonical/` to `PPO_RESULTS_DIR`. The historical
default is `legacy`. In PowerShell set variables with
`$env:PPO_GAE_MODE="canonical"`. Use a fresh directory for each budget.
The SB3 reference always uses library GAE. Training metadata records the
effective mask, seed, budget, Git revision when available and package versions.
The hyperparameter list of seeds describes defaults. The top-level seed identifies
each actual run. JAX canonical evaluation compiles the actor with JIT.

```bash
export PPO_GAE_MODE=canonical
export PPO_RESULTS_DIR="$PWD/runtime/cartpole50k"
python run_full_background.py --env CartPole-v1 --workers 4 --timesteps-scale 0.1 \
  --only sb3_torch,cleanrl_torch,cleanrl_sb3mode_torch,jax_sb3,jax_cleanrl \
  --seeds 0,1,2,3,4,5,6,7,8,9
python evaluate.py --env CartPole-v1 --workers 3
python analyze.py --env CartPole-v1

export PPO_RESULTS_DIR="$PWD/runtime/lunarlander1m"
python run_full_background.py --env LunarLander-v3 --workers 4 \
  --only sb3_torch,cleanrl_torch,cleanrl_sb3mode_torch,jax_sb3,jax_cleanrl \
  --seeds 0,1,2,3,4,5,6,7,8,9
python evaluate.py --env LunarLander-v3 --workers 3
python analyze.py --env LunarLander-v3
```

Use a fresh shell for the historical analysis below, or unset both variables.

### Canonical results

* [CartPole 50k means](results_cartpole50k/canonical/tables/stats_CartPole-v1.csv)
  and [contrasts](results_cartpole50k/canonical/tables/contrasts_CartPole-v1.md).
  Five arms × ten training seeds × 100 deterministic evaluation episodes.
  The nominal 50,000-step budget rounds down to 49,152 (24 full rollouts).
  JAX CleanRL has the highest sample mean (488.93). The within-JAX difference
  is −30.28 [−85.16, 12.11]. None of the six contrasts passes Holm at 5%.
  Reanalyse with `PPO_GAE_MODE=canonical PPO_RESULTS_DIR=results_cartpole50k python analyze.py --env CartPole-v1`.
  The historical matrix used different packages, including Torch 2.5.1
  and NumPy 2.4.6 in some arms. Differences across these two matrices
  cannot be attributed solely to the GAE change.

* [LunarLander 1M means](results/canonical/tables/stats_LunarLander-v3.csv)
  and [contrasts](results/canonical/tables/contrasts_LunarLander-v3.md).
  Five arms × ten training seeds × 100 deterministic evaluation episodes.
  The effective budget was 999,424 steps (488 full rollouts). JAX SB3 minus
  JAX CleanRL was +24.59 [−12.42, 61.19], raw p = 0.2461 and Holm p = 1.
  None of the six contrasts passes Holm at 5%. The historical Q5 result
  did not replicate at that threshold. Package versions and GAE both changed.
  The four single-delta ablations remain historical.
  Reanalyse with `PPO_GAE_MODE=canonical PPO_RESULTS_DIR=results python analyze.py --env LunarLander-v3`.

| Canonical arm | CartPole 50k | LunarLander 1M |
|---|---:|---:|
| SB3 library | 457.56 ± 74.28 | 131.37 ± 93.62 |
| Manual Torch CleanRL | 475.39 ± 39.25 | 116.78 ± 41.03 |
| Manual Torch SB3 bridge | 406.02 ± 105.96 | 154.90 ± 67.38 |
| JAX SB3 | 458.66 ± 75.22 | 137.07 ± 76.44 |
| JAX CleanRL | 488.93 ± 22.59 | 112.48 ± 22.65 |

Cells give mean return ± sample SD across ten training seeds.
The effective training budgets use whole rollouts. The tests below apply
to both historical and canonical tables. Several repository revisions
appear in metadata because other study changes were committed during training.

## 5. Reading the results

Q5 compares two specifications in the same JAX implementation. Q4 and Q6
use the manual Torch bridge. A wide interval around a small estimate can
include important effects in either direction. Equivalence would require a
predefined margin and an appropriate test. Training curves and evaluation
returns are separate endpoints.

## 6. Files

`config.py` hyperparameters; `specs.py` deltas; `variants.py` arms;
`train_*.py` training scripts; `jax_run_fast.py` (the default JAX backend of
`train_jax_ppo.py`: the entire update jitted per epoch via `lax.scan`; same
math as `jax_run.py`, which stays in the repo as a readable/legacy reference,
~3× slower); `sb3_shim.py` cv2/NumPy2 compatibility; `evaluate.py`,
`analyze*.py`, `plot_*.py` evaluation/statistics/figures; `run_all.py`
sequential orchestrator; `run_full_background.py` resume-safe parallel
runner (checks metadata and budget before reuse).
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

In a fresh shell with default mode, regenerate without training using `python analyze.py`, then
`PPO_RESULTS_DIR=results_cartpole50k python analyze.py --env CartPole-v1` in Bash.
The tables supersede the earlier bootstrap tail counts, which excluded zero ties.

## 8. Interpretation and errata

The manual timeout bootstrap originally read a missing observation key and
the clipped value loss omitted the MSE factor. The historical study reports
retraining the affected arms after correcting those two issues.

The historical manual arms share a shifted GAE mask. They use the next
transition's done flag within a rollout, so an episode can bootstrap from
the next episode. The canonical setting uses the current transition.
This distinction limits historical comparisons against library SB3.

The [separate paired probe](probe_gae/README.md) tested manual Torch alone.
CartPole final training scores with 15 pairs gave a canonical minus legacy
difference of −20.5 (95% CI [−70.8, 29.8]). On LunarLander the 41 pairs
evaluated over 200 episodes gave −21.1 [−36.9, −5.4], paired t p = 0.0098.
These effects need not transfer to other arms, endpoints or budgets.
