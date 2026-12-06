"""
Equal-effort hyperparameter search for TD baselines outside Pendulum-v1:
  * Double DQN on CartPole-v1 (50k steps) and Acrobot-v1 (50k steps)
  * SAC and TD3 on MountainCarContinuous-v0 (50k steps)

Protocol matches Section 6.10:
  * 12 random configurations per (algo, env) pair (rng seed 2026);
  * 2 tuning seeds (1001, 1002) scored on 100 test episodes with tuning test seed 77777;
  * best configuration and default configuration evaluated on 5 reporting seeds
    [42, 101, 202, 303, 404] with test seed 99999.
Parallelized across trials/seeds via ProcessPoolExecutor.
Results saved to results/hparam_search_td_other_envs.json (resumable).
"""
import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "hparam_search_td_other_envs.json")
N_TRIALS = 12
TUNE_SEEDS = [1001, 1002]
TUNE_TEST_SEED = 77777
REPORT_TEST_SEED = 99999
FINAL_SEEDS = [42, 101, 202, 303, 404]

TASKS = {
    "dqn_cartpole": dict(
        algo="dqn",
        env="CartPole-v1",
        steps=50000,
        space=dict(
            lr=[3e-4, 1e-3, 3e-3],
            hidden=[64, 128],
            batch=[64, 128],
            gamma=[0.98, 0.99],
            target_every=[100, 250, 500],
            eps_frac=[0.1, 0.2, 0.5],
        ),
        default=dict(lr=1e-3, hidden=64, batch=64, gamma=0.99, target_every=250, eps_frac=0.2),
    ),
    "dqn_acrobot": dict(
        algo="dqn",
        env="Acrobot-v1",
        steps=50000,
        space=dict(
            lr=[3e-4, 1e-3, 3e-3],
            hidden=[64, 128],
            batch=[64, 128],
            gamma=[0.98, 0.99],
            target_every=[100, 250, 500],
            eps_frac=[0.1, 0.2, 0.5],
        ),
        default=dict(lr=1e-3, hidden=64, batch=64, gamma=0.99, target_every=250, eps_frac=0.2),
    ),
    "sac_mountaincar": dict(
        algo="sac",
        env="MountainCarContinuous-v0",
        steps=50000,
        space=dict(
            lr=[1e-4, 3e-4, 1e-3],
            hidden=[64, 128, 256],
            gamma=[0.99, 0.995],
            tau=[0.005, 0.01, 0.02],
            batch=[128, 256],
            start_steps=[1000, 5000],
            target_entropy=[-0.5, -1.0, -2.0],
        ),
        default=dict(lr=3e-4, hidden=64, gamma=0.99, tau=0.005, batch=256, start_steps=1000, target_entropy=-1.0),
    ),
    "td3_mountaincar": dict(
        algo="td3",
        env="MountainCarContinuous-v0",
        steps=50000,
        space=dict(
            lr=[1e-4, 3e-4, 1e-3],
            hidden=[64, 128, 256],
            gamma=[0.99, 0.995],
            tau=[0.005, 0.01, 0.02],
            batch=[128, 256],
            expl_noise=[0.1, 0.3, 0.5],
            start_steps=[1000, 5000],
        ),
        default=dict(lr=3e-4, hidden=64, gamma=0.99, tau=0.005, batch=256, expl_noise=0.1, start_steps=1000),
    ),
}


def _eval_one_worker(args):
    algo, env_name, steps, cfg, seed, test_seed = args
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rl_baselines

    r = rl_baselines.run(
        algo,
        env_name,
        seed,
        steps,
        hp=cfg,
        eval_at={steps},
        test_seed=test_seed,
        verbose=False,
    )
    m = r["evals"][str(steps)]
    return float(m["test_mean"]), float(m["success_rate_pct"])


def _eval_trial_worker(args):
    idx, algo, env_name, steps, cfg = args
    t0 = time.time()
    sc = [_eval_one_worker((algo, env_name, steps, cfg, s, TUNE_TEST_SEED)) for s in TUNE_SEEDS]
    return idx, cfg, float(np.mean([x[0] for x in sc])), float(np.mean([x[1] for x in sc])), time.time() - t0


def _eval_final_worker(args):
    label, seed, algo, env_name, steps, cfg = args
    t0 = time.time()
    m, sp = _eval_one_worker((algo, env_name, steps, cfg, seed, REPORT_TEST_SEED))
    return label, seed, m, sp, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for key in a.tasks:
        task = TASKS[key]
        r = rec.setdefault(key, {"algo": task["algo"], "env": task["env"], "steps": task["steps"], "trials": [], "final": {}})
        rng = np.random.default_rng(2026)
        cfgs = [{k: v[int(rng.integers(len(v)))] for k, v in task["space"].items()} for _ in range(N_TRIALS)]

        # Preserve already-done trials in a dict indexed by trial idx
        done_trials = {i: t for i, t in enumerate(r["trials"])}
        pending = [(i, task["algo"], task["env"], task["steps"], cfg) for i, cfg in enumerate(cfgs) if i not in done_trials]
        if pending:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(_eval_trial_worker, p) for p in pending]
                for fut in as_completed(futs):
                    idx, cfg, score, succ, dt = fut.result()
                    done_trials[idx] = {"config": cfg, "tune_score": score, "tune_success": succ}
                    r["trials"] = [done_trials[i] for i in sorted(done_trials)]
                    json.dump(rec, open(OUT, "w"), indent=1)
                    print(f"[TD-tune] {key} trial {idx:2d}/{N_TRIALS} score={score:.1f} succ={succ:.1f}% ({dt:.1f}s) {cfg}", flush=True)

        r["trials"] = [done_trials[i] for i in range(N_TRIALS)]
        best = max(r["trials"], key=lambda t: t["tune_score"])["config"]
        r["best_config"] = best
        r["default_config"] = task["default"]
        json.dump(rec, open(OUT, "w"), indent=1)

        final_jobs = []
        for label, cfg in (("best", best), ("default", task["default"])):
            done = r["final"].setdefault(label, {})
            for s in FINAL_SEEDS:
                if str(s) not in done:
                    final_jobs.append((label, s, task["algo"], task["env"], task["steps"], cfg))

        if final_jobs:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(_eval_final_worker, j) for j in final_jobs]
                for fut in as_completed(futs):
                    label, s, m, sp, dt = fut.result()
                    r["final"][label][str(s)] = {"test_mean": m, "success_pct": sp}
                    json.dump(rec, open(OUT, "w"), indent=1)
                    print(f"[TD-final] {key} {label} seed={s} mean={m:.1f} succ={sp:.1f}% ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
