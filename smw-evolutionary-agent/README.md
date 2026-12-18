# SMW evolutionary agent

This project compares two controllers from a shared BizHawk savestate.
[MarIO.lua](MarIO.lua) evolves the weights and connections of a neural network
using NEAT. [MarIO_GP.lua](MarIO_GP.lua) evolves a symbolic tree for each of
eight buttons. Both sample tiles and sprites around Mario. See the
[operator and complexity notes](docs/comparison.md).

## One hour per seed

In [ten paired runs per algorithm](paired/dac10c134ec04477/manifest.json)
on Yoshi’s Island 1, **neither controller triggered the goal**.
NEAT reached farther in nine pairs. GP set the single highest X at 4,530
on seed 404. NEAT’s maximum was 3,676 on the same seed. Median maximum X
was 3,155.5 for NEAT and 717.5 for GP. All runs started at X = 16.

| Mean of ten per-seed measurements | NEAT | GP | Holm p |
|---|---:|---:|---:|
| Maximum X, first 2,187 evaluations | 1,799.2 | 1,150.2 | 0.5469 |
| Maximum X, one hour | 2,965.7 | 1,254.7 | 0.0176 |
| Fitness AUC per evaluation, first 2,187 | 415.76 | 391.83 | 0.7910 |
| Fitness AUC per second, one hour | 1,212.35 | 480.99 | 0.0156 |

![Maximum X per seed at equal evaluation counts and after one hour](docs/figures/smw_hour_positions.png)

NEAT completed 39,906 evaluations and GP 37,362. The common cutoff is the
shortest run (GP 404). The timed comparisons favor NEAT under this setup.
At equal counts both comparisons remain inconclusive. The exploratory
[contrasts](paired/dac10c134ec04477/contrasts.csv) use all 1,024 sign flips
of paired differences, a two-sided mean statistic including ties, and Holm
adjustment over these four tests. They assume independent pairs and sign
symmetry under the null. Five concurrent emulators shared one host.
Performance may depend on load, population sizes and the initial state.

[Goal counts](paired/dac10c134ec04477/goals_3600s.json) use one binary outcome
per seed and algorithm. The exact two-sided McNemar test compares discordant
pairs. With zero discordant pairs its value is left null. Repeated successes
within a run count only once for this comparison. The position tables also
report total and common-budget goal counts and the first successful evaluation
and second (blank if absent).

| Elapsed time | Mean NEAT maximum X | Mean GP maximum X | Common evaluation count |
|---|---:|---:|---:|
| [15 min](paired/dac10c134ec04477/positions_900s.csv) | 1,799.3 | 614.1 | 778 |
| [30 min](paired/dac10c134ec04477/positions_1800s.csv) | 2,546.7 | 718.6 | 1,299 |
| [60 min](paired/dac10c134ec04477/positions_3600s.csv) | 2,965.7 | 1,254.7 | 2,187 |

The first two rows use prefixes of the same runs. Rebuild the reports from
the archived CSVs without BizHawk. Only the plot needs Matplotlib.

```powershell
$d = "paired/dac10c134ec04477"
python report_positions.py $d --seconds 900
python report_positions.py $d --seconds 1800
python report_positions.py $d --contrasts "$d/contrasts.csv" --plot docs/figures/smw_hour_positions.png
```

## Reproduction

The paired runner was tested on Windows with Python 3.11 and BizHawk 2.9.1.
Install [BizHawk](https://github.com/TASEmulators/BizHawk/releases) with the
prerequisites for your release. Set `BIZHAWK_HOME` to its installation directory
if needed. Place your own `Super Mario World (USA).sfc` in that directory.
Run `python setup_environment.py` to check prerequisites. Then run
`python prepare_level.py` to create the ignored local `runtime/yi1.state`.
It boots a temporary copy without prior save RAM, waits for the overworld,
pulses Left and enters **Yoshi's Island 1**. The map label was checked
visually. The generator and both controllers require game mode 20, level
identifier 41 and a clear message flag. The benchmark creates this file if
missing and uses a private copy under the filename `DP1.state`.
The original emulator state is preserved. Compare hashes in the manifest
before pooling runs. Regenerating a state may change its binary hash.

From this directory run the following commands separately.

```bash
python benchmark.py --pilot --duration 30 --seeds 42
python benchmark.py --duration 3600 --workers 5 --seeds 42 101 202 303 404 505 606 707 808 909
```

The first command keeps a smoke test under ignored `runtime/`. The second
budgets one hour per algorithm per seed (20 emulator-hours). Five workers
run up to five pairs concurrently, taking about four hours plus setup on
an uninterrupted host. Each pair runs sequentially, alternating which
algorithm starts across the seed list. Each run uses a temporary emulator
copy and a seeded Lua RNG. Allow disk space and CPU for every worker.
The default is one worker. Avoid concurrent launches targeting the same
output folder. The clock includes emulator startup. Lua requests 600% speed.
Host load affects the number of completed evaluations.

The standard-library runner prints the output directory. Its name under
[paired](paired/) derives from the seed list, duration, timeout, worker count
and SHA-256 hashes of the executable, ROM, state and scripts listed in
`manifest.json`. Rerunning the same command with identical inputs skips
finished runs after checking log and champion checksums. A partial run
starts over. The runner checks for early exits, empty or malformed logs and
stalls (no recent log write for over 120 seconds at a periodic check).
The published run used CRLF line endings for `prepare_level.py`. Its Git
version is identical after normalizing to LF. A fresh checkout may produce
a different run ID even when the emulator state contents match. Use the
printed directory for new runs. No cross-platform determinism is assumed.

For interactive inspection at normal speed use
`python launch_mario.py --speed 100 --timeout-frames 60` (add `--gp` for GP).
The interactive defaults are 600 percent and 20 frames. Each individual starts
from the same state. Both controllers [suppress the savestate notification](https://github.com/TASEmulators/BizHawk/blob/2.9.1/src/BizHawk.Client.Common/lua/CommonLibs/SaveStateLuaLibrary.cs)
and check the load result. They still reset between individuals.
The inactivity counter resets on new rightmost X, decrements every frame and
receives a bonus of one quarter of the total elapsed frames. With no advance
beyond the start, the 20-frame threshold typically gives 26–27 frames before
reset and the 60-frame threshold gives 79–80. Moving left can still count
as inactivity. Change the benchmark threshold with `--timeout-frames`.
Keep the setting fixed within each comparison. The setup and launch helpers can copy files
into your emulator installation. They are separate from the isolated benchmark.

## Metrics and files

* Each headerless event CSV records Unix second, generation, raw fitness,
  rightmost X, elapsed frames, final X and Y, A/B rising edges, game mode,
  player state, reason, level ID, previous and final end-level timer.
  A button press need not produce a jump. `timeout` includes inactivity
  after death. The label alone cannot identify the cause.
* [The detector](trial.lua) starts with the [SMW end-level timer](https://media.smwcentral.net/Iceguy/ram.htm)
  at WRAM `$1493` equal to zero. Two consecutive nonzero samples trigger
  `goal`. Leaving mode 20 or level 41, or observing death (`$71 = 9`),
  disarms detection for that attempt. This measures the start of the
  level-ending sequence. It does not confirm saved overworld progress.
* Raw fitness is rightmost X minus half the frame count, plus 1,000 for
  `goal`, with exact zero mapped to −1. GP applies a size penalty during
  selection. The paired benchmark records scores before that penalty.
* `summary.json` reports the running best with a floor of zero, the number of
  evaluations, and two normalized areas. `auc_eval` averages the running best
  through the shortest evaluation count across all runs in the manifest.
  `auc_seconds` integrates the step function over the full launch budget,
  starting at zero. Timestamps have one-second resolution. The final best uses
  every completed evaluation, including those after the common count.

## Detector control

Run `python jump_probe.py --goal-check` after preparing the state. This
[isolated diagnostic](goal_probe.lua) changes player coordinates and
temporary invulnerability in emulator RAM to bypass hazards. It stops
writing those bytes at frame 1,594 and holds Right until the timer starts.
The [recorded control](docs/goal_probe.csv) shows release at X = 4,793,
first activation at X = 4,824, confirmation one frame later at X = 4,825,
then mode 14. The diagnostic never writes the timer. It validates one
positive path and is excluded from every training statistic.

## Replay and verification

All [32 distinct archived picks](paired/dac10c134ec04477/verified.csv)
matched in BizHawk. The first command plays the farthest attempt, GP 404.
No `goal` pick is available in this batch. To see NEAT’s farthest attempt,
use `--run neat_404 --pick farthest`. For the highest raw score in any
given run, use `--pick best`.

After setup and state preparation, use the directory printed by the runner
or the published folder below. A replay needs no retraining.

```powershell
python replay.py paired/dac10c134ec04477 --run gp_404 --pick farthest --speed 100
python replay.py paired/dac10c134ec04477 --verify
```

Each `<algorithm>_<seed>.champions.json` selects the first highest raw score
(`best`), greatest X (`farthest`) and highest scoring finish (`goal`, if any).
Indices refer to one-based event rows. Shared picks are stored once.
NEAT saves the maximum neuron ID followed by source, target, weight,
innovation and enabled flag per gene. GP saves eight prefix trees in
A, B, X, Y, Up, Down, Left, Right order. Each frame has one two-digit hex
input mask in that order from low to high bit. These are individual
snapshots. Resuming evolution would need the population and RNG state.

Playback uses the recorded inputs. It checks the ROM, executable, detector,
archive, events and initial state. If the raw state hash differs, every ZIP
member must match the fingerprints in `state_identity.json`. Verification
at 600% checks each distinct pick against its event row for X maximum,
frames, terminal coordinates, mode, player state, reason, level and timer
samples. It writes `verified.csv` after all match. This tests trajectories
at those endpoints. It does not re-evaluate the serialized policies or
compare every intermediate RAM value. Use `--speed` from 1 to 600 percent
to change playback speed.

## Historical protocol

The remaining benchmark sections use the previous 11-column logs, ending
at the reason field. They used a bonus above X = 4,816 without observing
the goal timer. They lack replay archives. Use revision `551521a` for the
old benchmark commands. Current reporting tools can read the old level logs.
Keep these results separate from the ten one-hour pairs.

## Verified 180-second comparison

The [ten pairs](paired/c1432af2338b12ac/positions_180s.csv) use the verified
state and threshold 20. The two budgets answer different questions.
NEAT evaluated 787.9 individuals on average per run and GP evaluated 256.9.
An equal-count comparison ends at 181 evaluations. This is less than NEAT’s
initial population of 300, whereas GP has a population of 40.

| Endpoint, mean over ten seeds | NEAT | GP | Holm p |
|---|---:|---:|---:|
| Rightmost X, first 181 evaluations | 137.5 | 397.8 | 0.0176 |
| Rightmost X, full 180 seconds | 720.1 | 448.6 | 0.0781 |
| Fitness AUC per evaluation, first 181 | 37.74 | 203.72 | 0.0078 |
| Fitness AUC per second, full 180 seconds | 178.80 | 248.47 | 0.1426 |

GP reached farther in nine of ten pairs under equal counts. The full-time
median rightmost X was 482 for NEAT and 483 for GP. NEAT’s mean is sensitive
to seed 505, which reached X = 2,210. The timed endpoints are inconclusive.
[Exploratory tests](paired/c1432af2338b12ac/contrasts.csv) enumerate all
1,024 sign assignments of the paired mean difference, two-sided with ties,
assuming independent seed pairs and sign symmetry under the null. Holm
adjustment covers these four endpoints. The CPU was shared with PPO runs.
The figure uses observed coordinates and different vertical scales.

![Observed rightmost positions by training seed](docs/figures/smw_trajectory_heatmap.png)

Regenerate the table and figure from saved logs with Matplotlib installed:

```bash
python report_positions.py paired/c1432af2338b12ac --contrasts paired/c1432af2338b12ac/contrasts.csv --plot docs/figures/smw_trajectory_heatmap.png
```

## Longer run on seed 42

One additional pair ran for 3,600 seconds per controller at the default
threshold of 20. The shorter horizons below are prefixes of the same two
recordings. They share observations and are not independent replications.
The full logs contain 4,152 NEAT and 4,209 GP evaluations.

| Elapsed time | NEAT max X | GP max X | First N evaluations each | NEAT max X at N | GP max X at N |
|---|---:|---:|---:|---:|---:|
| [15 min](paired/5a8fce108e2bce5b/positions_900s.csv) | 843 | 499 | 1,114 | 494 | 499 |
| [30 min](paired/5a8fce108e2bce5b/positions_1800s.csv) | 2,212 | 499 | 2,209 | 848 | 499 |
| [60 min](paired/5a8fce108e2bce5b/positions_3600s.csv) | 3,835 | 717 | 4,152 | 3,835 | 717 |

The [best scores](paired/5a8fce108e2bce5b/summary.json) were 2,626.5 for
NEAT and 499.5 for GP. The highest score and farthest position need not
belong to the same individual. In the [NEAT log](paired/5a8fce108e2bce5b/neat_42.csv)
all 31 observations reaching beyond X = 3,000 ended with game mode 14,
also seen on the overworld. A return to the map alone cannot distinguish
completion from death. Neither algorithm crossed the inherited bonus
threshold of 4,816, which has not been validated as a finish detector for
this level. These data establish distance only. One seed cannot establish
a general advantage.

```bash
python benchmark.py --duration 3600 --seeds 42
python report_positions.py paired/5a8fce108e2bce5b --seconds 900
python report_positions.py paired/5a8fce108e2bce5b --seconds 1800
python report_positions.py paired/5a8fce108e2bce5b --seconds 3600
```

## Short verified benchmark

The [first ten 30-second pairs](paired/31f7bcec4b687ea0/positions_30s.csv)
used the original inactivity setting of 20 and the visible load notification.
The shortest log contains 56 individuals. Mean rightmost X over the first
56 evaluations was 166.1 for NEAT and 338.1 for GP (one maximum per seed).
Out of all attempts, 34/1,003 NEAT and 175/665 GP moved beyond initial X = 16.
The longest NEAT evaluation lasted 903 frames. These short runs mostly
measure the initial population. NEAT uses 300 members and GP uses 40.
A run with fewer than 300 NEAT evaluations cannot assess NEAT across generations.
Use `python report_positions.py paired/31f7bcec4b687ea0` to reproduce the CSV.

### Does the reset happen too soon?

Two further ten-seed batches ran for 30 seconds per arm, with the load
notification suppressed throughout. The same script hashes, state and seeds
were used at both thresholds. Rightmost X is an absolute map coordinate,
starting at 16. Each distance result averages one maximum per seed.

| Inactivity setting | Controller | Median frames | Trials advancing right | Mean max X in 30 s | Mean max X in first 31 |
|---|---|---:|---:|---:|---:|
| [20](paired/238ea23fda224061/positions_30s_n31.csv) | NEAT | 27 | 35 / 1,220 | 176.9 | 158.9 |
| 20 | GP | 27 | 226 / 769 | 367.0 | 274.9 |
| [60](paired/ac483b710906a772/positions_30s.csv) | NEAT | 80 | 11 / 519 | 97.5 | 97.5 |
| 60 | GP | 80 | 95 / 467 | 310.7 | 293.2 |

A larger threshold allowed more time before reset and fewer attempts in
30 seconds. With 31 attempts per run, GP reached the same maximum X on nine
pairs and improved on one. NEAT improved on one, tied on four and regressed
on five. These are descriptive results. The batches ran in sequence and host
load varied. Most attempts did not advance right, which includes idle agents
and agents moving left. The threshold also changes the frame penalty, so
raw fitness differences cannot isolate movement. The published default
remains 20. Reproduce the comparison with the commands below.

```bash
python benchmark.py --duration 30 --timeout-frames 20 --seeds 42 101 202 303 404 505 606 707 808 909
python benchmark.py --duration 30 --timeout-frames 60 --seeds 42 101 202 303 404 505 606 707 808 909
python report_positions.py paired/238ea23fda224061 --common-n 31
python report_positions.py paired/ac483b710906a772
```

New run IDs can differ. When comparing new batches, use the minimum count
across both batches as `--common-n` in each report.

## Why the historical plateau is unreliable

The local legacy `DP1.state` (SHA-256 starting `07f2d6ca`) loaded the
welcome message sequence. The old generator accepted game mode 20 and
X ≥ 100, which also occur there. The [state trace](docs/state_probe.csv)
shows level ID 0 and the message flag rising at frame 40 with X = 184.
A visual check confirmed the welcome message. In a [controlled sweep](docs/jump_probe.csv),
holding Right + Y with 17 jump schedules reached X = 184 in all cases.
At timeout 20 the raw score was 184 − 78/2 = 145. At timeout 60 it was
184 − 131/2 = 118.5. No obstacle identification follows from those scores.

The [30-second](paired/d3b7231b30ed43f7/summary.json) and
[180-second](paired/920e2387e6d8f4f1/summary.json) diagnostics with seed 42
used that intro state. They are excluded from level performance comparisons.
To repeat just the diagnosis with the original state present in BizHawk,
run `python jump_probe.py` and `python jump_probe.py --state-check`.
The archived five pairs have no state hash, so their exact level remains unverified.

## Historical evidence

The [five archived pairs](docs/multiseed_smw_summary.md) all report a maximum
of 145 after 180 seconds. Legacy NEAT logs sample each individual and GP logs
summarize generations with a size penalty. Their AUCs and tests on those AUCs
cannot support a sample efficiency claim. Reproduce this archive with NumPy
and SciPy installed using `python run_multiseed_smw.py --summarize-only`.
The [older complexity table](docs/comparative_metrics_summary.md) and
[plot](docs/figures/smw_pareto_complexity_progress.png) describe a separate
run. Regeneration with `plot_comparative_progress.py` needs its original
local logs and pools, NumPy, pandas and Matplotlib.

## References

1. Stanley, K. O., & Miikkulainen, R. (2002). Evolving Neural Networks through Augmenting
   Topologies. *Evolutionary Computation*, 10(2), 99-127.
   https://doi.org/10.1162/106365602320169811

2. Koza, J. R. (1992). *Genetic Programming: On the Programming of Computers by Means of
   Natural Selection*. MIT Press.

3. Poli, R., Langdon, W. B., & McPhee, N. F. (2008). *A Field Guide to Genetic Programming*.
   Lulu.com. http://www.gp-field-guide.org.uk/

4. SethBling (2015). *MarI/O - Machine Learning for Video Games*. YouTube.
   https://www.youtube.com/watch?v=qv6UVOQ0F44

5. Luke, S. (2013). *Essentials of Metaheuristics* (2nd ed.). Lulu.com.
   https://cs.gmu.edu/~sean/book/metaheuristics/

6. Langdon, W. B., & Poli, R. (2002). *Foundations of Genetic Programming*. Springer.

7. BizHawk Lua API Reference: http://tasvideos.org/BizHawk/LuaFunctions.html
