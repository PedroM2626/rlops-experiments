"""Unified deterministic evaluation for all arms."""
from functools import lru_cache
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import config
import variants
from variants import VARIANTS


def eval_sb3_zip(env_id, model_path, n_ep):
    """Rolls out ``n_ep`` greedy episodes of an SB3 ``.zip`` (``predict(deterministic=True)``, so
    the critic head is unused) on fixed seeds ``EVAL_SEED_OFFSET + i``; returns undiscounted returns."""
    import sys as _sys
    _sys.path.insert(0, str(config.BASE_DIR))
    from sb3_shim import ensure_sb3_importable
    ensure_sb3_importable()
    from stable_baselines3 import PPO
    import gymnasium as gym
    model = PPO.load(str(model_path), device="cpu")
    out = []
    for i in range(n_ep):
        env = gym.make(env_id)
        obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + i)
        tot, done = 0.0, False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(act)
            tot += float(r)
            done = bool(term or trunc)
        out.append(tot)
        env.close()
    return out



@lru_cache(maxsize=1)
def _canonical_actor():
    import jax
    from jax_fwd import forward

    @jax.jit
    def actor(params, obs):
        return forward(params, obs)[0]

    return actor


def eval_jax_npz(env_id, model_path, n_ep):
    """Same greedy protocol on saved JAX ``.npz`` params: takes the argmax of the actor logits
    (critic head unused) over the same fixed eval seeds, so it is comparable with ``eval_sb3_zip``."""
    import jax.numpy as jnp
    import gymnasium as gym
    from jax_fwd import forward
    with np.load(model_path) as z:
        params = {k: jnp.asarray(z[k]) for k in z.files}
    # Keep the original eager path for historical runs.
    actor = _canonical_actor() if config.GAE_MODE == "canonical" else None
    out = []
    for i in range(n_ep):
        env = gym.make(env_id)
        obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + i)
        tot, done = 0.0, False
        while not done:
            batch = np.asarray(obs, dtype=np.float32)[None, :]
            logits = actor(params, batch) if actor else forward(params, jnp.asarray(batch))[0]
            obs, r, term, trunc, _ = env.step(
                int(np.asarray(logits)[0].argmax()))
            tot += float(r)
            done = bool(term or trunc)
        out.append(tot)
        env.close()
    return out


def _eval_worker(args):
    env_id, ext, mp_str, n_ep = args
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    import sys as _sys
    _sys.path.insert(0, str(config.BASE_DIR))
    mp = Path(mp_str)
    if ext == "zip":
        return eval_sb3_zip(env_id, mp, n_ep)
    if ext == "pt":
        from eval_torch import eval_torch_pt
        return eval_torch_pt(env_id, mp, n_ep)
    return eval_jax_npz(env_id, mp, n_ep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None, choices=config.ENVS)
    ap.add_argument("--incremental", action="store_true",
                    help="Preserve already-evaluated columns from eval_rewards_<env>.csv")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel worker processes for evaluation (default: 1)")
    args = ap.parse_args()
    envs = [args.env] if args.env else list(config.ENVS)
    variants.ensure_dirs()

    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(config.BASE_DIR))
    from eval_torch import eval_torch_pt

    for env_id in envs:
        per_seed: dict[str, list[float]] = {}
        tdir = Path(variants.TABLES_DIR)
        existing_csv = tdir / f"eval_rewards_{env_id}.csv"
        if args.incremental and existing_csv.exists():
            with open(existing_csv, encoding="utf-8") as f:
                rdr = list(csv.reader(f))
            if rdr:
                header = rdr[0]
                for ci, col in enumerate(header):
                    per_seed[col] = [float(row[ci]) for row in rdr[1:]]

        jobs = []
        for v in VARIANTS:
            vid = v["id"]
            ext = {"sb3_torch": "zip"}.get(
                vid, "pt" if vid in ("cleanrl_torch", "cleanrl_sb3mode_torch")
                else "npz")
            # discover seeds on disk (allows extra seeds beyond config.SEEDS)
            found = []
            for mp in sorted(variants.MODELS_DIR.glob(
                    f"{vid}_{env_id}_seed*.{ext}")):
                try:
                    seed = int(mp.stem.rsplit("_seed", 1)[1])
                except ValueError:
                    continue
                found.append((seed, mp))
            for seed, mp in sorted(found):
                col = f"{vid}__seed{seed}"
                if args.incremental and col in per_seed and len(per_seed[col]) == config.N_EVAL_EPISODES:
                    continue
                jobs.append((col, vid, seed, ext, str(mp)))

        if args.workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_eval_worker, (env_id, ext, mp_str, config.N_EVAL_EPISODES)): (col, vid, seed)
                        for col, vid, seed, ext, mp_str in jobs}
                for fut, (col, vid, seed) in futs.items():
                    rew = fut.result()
                    per_seed[col] = rew
                    print(f"  {vid} seed={seed}: mean={np.mean(rew):.2f} "
                          f"std={np.std(rew):.2f}", flush=True)
        else:
            for col, vid, seed, ext, mp_str in jobs:
                mp = Path(mp_str)
                if ext == "zip":
                    rew = eval_sb3_zip(env_id, mp, config.N_EVAL_EPISODES)
                elif ext == "pt":
                    rew = eval_torch_pt(env_id, mp, config.N_EVAL_EPISODES)
                else:
                    rew = eval_jax_npz(env_id, mp, config.N_EVAL_EPISODES)
                per_seed[col] = rew
                print(f"  {vid} seed={seed}: mean={np.mean(rew):.2f} "
                      f"std={np.std(rew):.2f}", flush=True)
        if not per_seed:
            print(f"[{env_id}] no models found, skipping")
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        cols = sorted(per_seed)
        with open(tdir / f"eval_rewards_{env_id}.csv", "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for i in range(config.N_EVAL_EPISODES):
                w.writerow([f"{per_seed[c][i]:.4f}" for c in cols])
        with open(tdir / f"eval_summary_{env_id}.csv", "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["variant", "seed", "mean", "std", "median",
                        "min", "max", "n"])
            for c in cols:
                r = np.asarray(per_seed[c])
                vid, seed = c.rsplit("__seed", 1)
                w.writerow([vid, seed, f"{r.mean():.4f}",
                            f"{r.std():.4f}", f"{np.median(r):.4f}",
                            f"{r.min():.4f}", f"{r.max():.4f}", len(r)])
        print(f"[{env_id}] wrote eval tables ({len(cols)} seeds)")


if __name__ == "__main__":
    main()
