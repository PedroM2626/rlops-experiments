# RLOps experiments

This repository contains empirical studies of PPO, evolutionary search and
game controllers. Each project provides its own training code and results.
Start with the tables below to inspect the evidence without training a model.

| Study | Question | Evidence |
|---|---|---|
| [PPO ecosystem](ppo-empirical-studies/01_ecosystem_benchmark/README.md) | How do implementations and tuning choices affect learning? | [Training records](ppo-empirical-studies/01_ecosystem_benchmark/results/) and [evaluations](ppo-empirical-studies/01_ecosystem_benchmark/results_eval/) |
| [PPO attribution](ppo-empirical-studies/02_factorial_attribution/README.md) | How do the implementation, loss and learning schedule interact? | [Historical paired contrasts](ppo-empirical-studies/02_factorial_attribution/results/tables/) and [50k CartPole](ppo-empirical-studies/02_factorial_attribution/results_cartpole50k/tables/) |
| [GAE boundary probe](ppo-empirical-studies/02_factorial_attribution/probe_gae/README.md) | What changes when the terminal mask uses the current transition? | [Paired seed data](ppo-empirical-studies/02_factorial_attribution/probe_gae/data/) |
| [Evolutionary strategies](evolutionary-strategies/README.md) | How do direct search, symbolic programs and distribution models compare? | [Results](evolutionary-strategies/results/) and [force sensitivity study](evolutionary-strategies/results/force_robustness.json) |
| [SMW](smw-evolutionary-agent/README.md) | How far do NEAT and symbolic GP controllers advance from the same state? | [Raw observations and manifests](smw-evolutionary-agent/paired/) and [state diagnostic](smw-evolutionary-agent/docs/state_probe.csv) |

## Reading the results

* **PPO.** The ecosystem study includes single-training-seed comparisons.
  Repeated evaluation episodes measure variability of a fitted policy.
  For the factorial study, the unit of inference is the paired training seed.
  Historical manual runs use a shifted GAE mask. Their corrected tables use
  observed mean differences, pointwise bootstrap intervals, inclusive paired
  sign-flip tests and Holm adjustment per table. Equal outcomes give p = 1.
  The historical LunarLander JAX specification contrast is +50.17 (adjusted p = 0.0352).
  No single ablation passes Holm against JAX CleanRL. See [methods and limits](ppo-empirical-studies/README.md).
* **Canonical CartPole.** In [the new 50k matrix](ppo-empirical-studies/02_factorial_attribution/results_cartpole50k/canonical/tables/contrasts_CartPole-v1.md)
  all five arms use the current transition at boundaries. None of six
  contrasts passes Holm at 5%. The ten paired seeds give wide intervals.
* **Evolutionary search.** SimpleGA, DE, OpenAI-ES, LinearGP, CartesianGP,
  CMA-ES and PBIL are studied across CartPole, Pendulum, Acrobot and
  MountainCarContinuous. TD baselines include SAC, TD3 and Double DQN.
  The separate force study evaluates two methods on CartPole with ten
  training seeds and 100 held-out resets per force. Timing is machine-dependent.
* **SMW.** The original local savestate showed the introduction. Its score of
  145 cannot support a level-performance claim. The current runner checks
  Yoshi’s Island 1 and records raw per-individual scores before GP parsimony.
  The historical per-generation GP AUC is unsuitable for comparison with
  per-evaluation NEAT AUC.

## Local setup and tests

Use separate virtual environments. The root [requirements](requirements.txt)
cover common tools only. For unit and data checks use Python 3.11 in a Git
checkout. From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.2.6 scipy==1.15.3 "jax[cpu]==0.6.2"
python -m unittest discover -s tests -p "test_*.py" -v
```

On Linux use `python3.11 -m venv .venv` and `source .venv/bin/activate`,
then the same pip and unittest commands. Without JAX the ES unit class is
skipped. [CI](.github/workflows/ci.yml) installs CPU JAX and runs the suite.
Tests compile tracked Python sources, parse JSON and CSV, regenerate PPO
contrasts in temporary directories and check paired SMW logs and ES records.
They do not launch BizHawk or retrain the studies.

## Reproduction paths

Run each block from the indicated directory, with its own active environment.
Use a fresh output directory or a separate checkout when training. Some
historical scripts overwrite files or resume from existing results.

### PPO

For Phase 1 use [its dependency file](ppo-empirical-studies/01_ecosystem_benchmark/requirements.txt).
The scripts read `PPO_ENV`, `PPO_SEED`, `PPO_TIMESTEPS` and `PPO_RUN_TAG`.
For Phase 2, from `ppo-empirical-studies/02_factorial_attribution/`:

```bash
python -m pip install -r requirements-torch.txt -r requirements-jax.txt
python -m pip check
python analyze.py
python probe_gae/analyze.py
```

With the default variables, analysis uses the saved historical reward matrices.
Follow the [canonical protocol](ppo-empirical-studies/02_factorial_attribution/README.md#canonical-gae-replication)
for new runs. Archived package versions appear in each run’s metadata.
The supported Torch pin changed to 2.8.0 for SB3 2.9.0.

### Evolutionary strategies

From `evolutionary-strategies/`:

```bash
python -m pip install -r requirements.txt
python run_force_robustness.py
python run_rl_baselines.py --algo sac --env Pendulum-v1 --steps 30000 --eval-at 30000 --out results/local_sac.json
```

See the [study guide](evolutionary-strategies/README.md) for the validation,
multiseed, ablation and tuning commands. The force runner rewrites its results
file, including measured timings.

### SMW

Use a local BizHawk installation and your own ROM. From
`smw-evolutionary-agent/` on Windows with Python 3.11:

```powershell
python setup_environment.py
python prepare_level.py
python benchmark.py --duration 180 --seeds 42 101 202 303 404 505 606 707 808 909
```

See the [SMW guide](smw-evolutionary-agent/README.md) for state checks,
interactive controls, timeouts, scoring and limitations.

## Data policy

Raw data, analysis scripts, summary tables and selected plots are versioned.
ROMs, emulator binaries, local states, model weights and virtual environments
are excluded by [.gitignore](.gitignore). Missing RLlib training observations
and inapplicable TD champion metrics are represented by JSON `null`. No
zero returns were imputed. The 19 migrated JSON files comprise 8 RLlib and
11 TD records, including historical TD results under `old_biased/`.
Consult the [license](LICENSE) and the attribution in individual sources.
