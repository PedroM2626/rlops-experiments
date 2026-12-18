# PPO Empirical Studies: Reproducibility, Ecosystem Variance, Factorial Attribution, and Advantage Mechanics

A comprehensive, two-phase empirical investigation into the reproducibility, algorithmic divergence, and mechanical levers of **Proximal Policy Optimization (PPO)** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)).

---

## 1. Study design

The [ecosystem study](01_ecosystem_benchmark/README.md) compares implementations
under several training budgets and tuning choices. Its configurations changed
between parts. The [factorial study](02_factorial_attribution/README.md)
pairs seeds across variants, with a PyTorch bridge to inspect library effects.
A [separate probe](02_factorial_attribution/probe_gae/README.md) isolates the
episode boundary convention in a manual Torch implementation.

## 2. Ecosystem results

Part 12 used **one training seed (42)** per configuration on LunarLander,
with a nominal one million training steps and 50 deterministic evaluation
episodes. The table describes the fitted policies. It cannot establish a
ranking across independent training seeds.

| Library | Mean Return | Median Return | Standard Deviation | Min Return | Max Return |
|---|---|---|---|---|---|
| **Tianshou** | **281.2** | **284.9** | 37.6 | 54.3 | 318.4 |
| **PyTorch Pure (CleanRL style)** | 265.4 | 270.1 | 31.7 | 86.1 | 303.9 |
| **CleanRL (Official)** | 235.0 | 258.3 | 73.4 | 31.3 | 302.2 |
| **Stable-Baselines3** | 231.3 | 263.2 | 88.8 | -22.6 | 302.6 |
| **JAX Pure** | 158.3 | 160.8 | 24.9 | 49.3 | 198.4 |
| **RLlib (Ray)** | 123.7 | 134.1 | 34.9 | 11.3 | 168.4 |
| **TorchRL** | 112.3 | 111.1 | 38.0 | 35.1 | 245.1 |

The [Phase 1 report](01_ecosystem_benchmark/README.md) includes historical
episode-level tests. They do not measure training-seed uncertainty. The
archived RLlib training curves contain 35 missing observations in eight files,
encoded as JSON null. Plots omit missing values when aggregating across seeds.

## 3. Factorial attribution

### Paired contrasts and ablations

The [reanalysis and all tables](02_factorial_attribution/README.md#7-reanalysis-of-historical-runs)
use paired sign flips with Holm adjustment and pointwise bootstrap intervals.
In historical LunarLander runs, JAX SB3 exceeds JAX CleanRL by 50.17 points (adjusted p = 0.0352).
No individual change passes Holm against CleanRL. The 50k CartPole estimate
has the opposite sign but remains inconclusive. The historical GAE difference
below limits comparisons with library SB3.

### Canonical replications

The [new CartPole matrix](02_factorial_attribution/results_cartpole50k/canonical/tables/contrasts_CartPole-v1.md)
includes five arms with ten seeds each and 49,152 training steps per seed.
JAX SB3 minus JAX CleanRL averaged −30.28 points [−85.16, 12.11].
None of the six contrasts passed Holm at 5%. Differences from historical
runs also reflect dependency changes. For a controlled mask comparison see
the dedicated probe.

The [canonical LunarLander matrix](02_factorial_attribution/results/canonical/tables/contrasts_LunarLander-v3.md)
used 999,424 steps per policy. The five arms used the same ten seeds as
the 50k CartPole replication, with 100 evaluation episodes per policy.
The within-JAX difference was +24.59 [−12.42, 61.19], Holm p = 1.
The historical significance did not repeat. No single-delta ablation
was retrained in this replication.

## 4. GAE indexing

In the historical manual implementations, `dones[t + 1]` can leak the value
of the next episode into a terminal advantage. The canonical mode uses
`dones[t]`. The [controlled probe](02_factorial_attribution/probe_gae/README.md)
compares the two conventions with a single manual Torch implementation.
In 41 paired LunarLander seeds the canonical score averaged 64.1 versus
85.3 historically, a difference of −21.1 [−36.9, −5.4]. The effect for
another budget, specification or library requires its own measurement.

## 5. Reproduction

Keep the two phases in separate environments. From `01_ecosystem_benchmark/`
using Bash, for a new tagged run:

```bash
python -m pip install -r requirements.txt
PPO_ENV=LunarLander-v3 PPO_SEED=42 PPO_TIMESTEPS=1000000 PPO_RUN_TAG=_local python scripts/train_cleanrl.py
```

From `02_factorial_attribution/`, with Python 3.11:

```bash
python -m pip install -r requirements-torch.txt -r requirements-jax.txt
python -m pip check
python analyze.py
PPO_RESULTS_DIR=results_cartpole50k python analyze.py --env CartPole-v1
python probe_gae/analyze.py
```

No model checkpoints are needed for the three analysis commands.
See the [replication instructions](02_factorial_attribution/README.md#canonical-gae-replication)
to retrain and evaluate the canonical matrix. Seed counts are per configuration.
Use a new results directory when changing the budget, dependencies or code.
