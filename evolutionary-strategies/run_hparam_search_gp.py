"""
Equal-effort hyperparameter search on Pendulum-v1 for Family 2 (LinearGP and CartesianGP).

Follows the exact protocol of run_hparam_search.py (Section 6.10):
  * 12 random configurations per algorithm (rng seed 2026);
  * 2 tuning seeds (1001, 1002) scored on 100 test episodes with tuning test seed 77777;
  * best configuration and default configuration evaluated on 10 reporting seeds
    [42, 101, 202, 303, 404, 505, 606, 707, 808, 909] with test seed 99999 (100 episodes).
Budget: G=40 generations, N_rollouts=8 (Pendulum GP regime).
Results saved to results/hparam_search_gp_pendulum.json (resumable).
"""
import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import jax
import jax.numpy as jnp

from src.family2_programs import LinearGP, CartesianGP
from src.benchmark import run_program_based
from src.evaluation import make_program_test_eval_fn

ENV = "Pendulum-v1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "hparam_search_gp_pendulum.json")
N_TRIALS = 12
TUNE_SEEDS = [1001, 1002]
TUNE_TEST_SEED = 77777
REPORT_TEST_SEED = 99999
G = 40
N = 8

SPACES = {
    "LinearGP": dict(
        pop_size=[16, 32, 64],
        prog_len=[24, 48, 96],
        n_extra_regs=[4, 8, 16],
        mut_rate=[0.05, 0.15, 0.30],
        cx_prob=[0.3, 0.7, 0.9],
    ),
    "CartesianGP": dict(
        pop_size=[8, 16, 32],
        n_cols=[20, 30, 50],
        mut_rate=[0.02, 0.05, 0.10, 0.20],
    ),
}

DEFAULTS = {
    "LinearGP": dict(pop_size=16, prog_len=48, n_extra_regs=8, mut_rate=0.15, cx_prob=0.7),
    "CartesianGP": dict(pop_size=8, n_cols=30, mut_rate=0.05),
}


def build_gp(name: str, cfg: dict):
    if name == "LinearGP":
        return LinearGP(
            obs_dim=3,
            act_dim=1,
            pop_size=cfg["pop_size"],
            prog_len=cfg["prog_len"],
            n_extra_regs=cfg["n_extra_regs"],
            mut_rate=cfg["mut_rate"],
            cx_prob=cfg["cx_prob"],
            best_so_far=False,
        )
    return CartesianGP(
        obs_dim=3,
        act_dim=1,
        pop_size=cfg["pop_size"],
        n_cols=cfg["n_cols"],
        mut_rate=cfg["mut_rate"],
        best_so_far=False,
    )


def evaluate_gp(name: str, cfg: dict, seed: int, test_seed: int):
    algo = build_gp(name, cfg)
    res = run_program_based(
        algo=algo,
        algo_name=name,
        env_name=ENV,
        family=2,
        n_generations=G,
        n_rollouts=N,
        seed=seed,
        log_every=9999,
    )
    test_fn = make_program_test_eval_fn(ENV, algo, n_episodes=100)
    rets = np.asarray(test_fn(jnp.asarray(res.best_program, jnp.int32), jax.random.PRNGKey(test_seed)))
    return float(rets.mean()), float((rets >= -200.0).mean() * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=list(SPACES))
    ap.add_argument("--final-seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404, 505, 606, 707, 808, 909])
    a = ap.parse_args()

    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in a.algos:
        r = rec.setdefault(name, {"trials": [], "final": {}})
        rng = np.random.default_rng(2026)
        cfgs = [{k: v[int(rng.integers(len(v)))] for k, v in SPACES[name].items()} for _ in range(N_TRIALS)]
        for i, cfg in enumerate(cfgs):
            if i < len(r["trials"]):
                continue
            t0 = time.time()
            sc = [evaluate_gp(name, cfg, s, TUNE_TEST_SEED) for s in TUNE_SEEDS]
            r["trials"].append({
                "config": cfg,
                "tune_score": float(np.mean([x[0] for x in sc])),
                "tune_success": float(np.mean([x[1] for x in sc])),
            })
            json.dump(rec, open(OUT, "w"), indent=1)
            print(f"[GP-tune] {name} trial {i:2d}/{N_TRIALS} score={r['trials'][-1]['tune_score']:.1f} ({time.time()-t0:.1f}s) {cfg}", flush=True)

        best = max(r["trials"], key=lambda t: t["tune_score"])["config"]
        r["best_config"] = best
        r["default_config"] = DEFAULTS[name]
        for label, cfg in (("best", best), ("default", DEFAULTS[name])):
            done = r["final"].setdefault(label, {})
            for s in a.final_seeds:
                if str(s) in done:
                    continue
                t0 = time.time()
                m, sp = evaluate_gp(name, cfg, s, REPORT_TEST_SEED)
                done[str(s)] = {"test_mean": m, "success_pct": sp}
                json.dump(rec, open(OUT, "w"), indent=1)
                print(f"[GP-final] {name} {label} seed={s} mean={m:.1f} succ={sp:.1f}% ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
