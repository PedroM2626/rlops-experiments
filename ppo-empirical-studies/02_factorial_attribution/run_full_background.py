"""Background runner: executes all missing (variant, env, seed) jobs in parallel."""
from __future__ import annotations
import subprocess
import json
import sys
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
_TIMESTEPS_SCALE = "1.0"

import config as _c
import variants as _v

def model_exists(vid: str, env_id: str, seed: int) -> bool:
    ext = "zip" if vid == "sb3_torch" else ("npz" if vid.startswith("jax") else "pt")
    base = f"{vid}_{env_id}_seed{seed}"
    model = _v.MODELS_DIR / f"{base}.{ext}"
    meta = _v.META_DIR / f"{base}.json"
    if not model.exists() or not model.stat().st_size or not meta.exists():
        return False
    run = json.loads(meta.read_text(encoding="utf8"))
    budget = _v.timesteps_for(env_id, float(_TIMESTEPS_SCALE))
    budget -= budget % _c.N_STEPS
    mode = "library" if vid == "sb3_torch" else _c.GAE_MODE
    if (run["total_timesteps"] != budget or run.get("gae_mode", "library" if vid == "sb3_torch" else "legacy") != mode
            or (run["variant"], run["env"], run["seed"]) != (vid, env_id, seed)):
        raise ValueError(f"Incompatible cached run {base}. Use a fresh PPO_RESULTS_DIR.")
    return True


def job_cmd(vid: str, env_id: str, seed: int) -> list[str]:
    v = next(x for x in _v.VARIANTS if x["id"] == vid)
    cmd = [v["script"], "--env", env_id, "--seed", str(seed),
           "--timesteps-scale", _TIMESTEPS_SCALE]
    if v["mode"]:
        cmd += ["--mode", v["mode"]]
    if v.get("abl"):
        cmd += ["--abl", v["abl"]]
    return cmd

def run_one(job):
    vid, env_id, seed = job
    cmd = job_cmd(vid, env_id, seed)
    log = _c.RESULTS_DIR / "logs" / f"{vid}_{env_id}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # JAX jobs: single thread pool is fastest on this machine (JIT dominated)
    if vid.startswith("jax"):
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
    # torch jobs also single-thread: tiny nets, avoids thrash when parallel
    else:
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"$ {PY} {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run([PY, *cmd], cwd=str(HERE), stdout=f,
                           stderr=subprocess.STDOUT, text=True, env=env)
    return (job, r.returncode)

def main(max_workers: int = 6, only: set[str] | None = None,
         seeds: list[int] | None = None):
    if only and not only <= set(_v.VARIANT_IDS):
        raise ValueError("Unknown variant")
    _v.ensure_dirs()
    seed_list = seeds if seeds else list(_c.SEEDS)
    jobs = []
    for env_id in _c.ENVS:
        for v in _v.VARIANTS:
            if only and v["id"] not in only:
                continue
            for seed in seed_list:
                if not model_exists(v["id"], env_id, seed):
                    jobs.append((v["id"], env_id, seed))
    print(f"[runner] missing jobs: {len(jobs)}", flush=True)
    for j in jobs:
        print(f"  {j[0]} {j[1]} seed={j[2]}", flush=True)
    ok = True
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for (job, rc) in ex.map(run_one, jobs):
            status = "OK" if rc == 0 else f"FAIL({rc})"
            print(f"[runner] done {job} -> {status}", flush=True)
            ok &= (rc == 0)
    print(f"[runner] ALL {'OK' if ok else 'WITH FAILURES'}", flush=True)
    if not ok:
        raise SystemExit(1)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--env", default=None)
    ap.add_argument("--only", default=None,
                    help="comma-separated variant ids (e.g. jax_sb3,jax_cleanrl)")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated seeds (default: config.SEEDS)")
    ap.add_argument("--timesteps-scale", default="1.0",
                    help="scale factor for TOTAL_TIMESTEPS (default: 1.0)")
    _a = ap.parse_args()
    _TIMESTEPS_SCALE = str(_a.timesteps_scale)
    if _a.env:
        _c.ENVS = [_a.env]
    _only = set(_a.only.split(",")) if _a.only else None
    _seeds = ([int(x) for x in _a.seeds.split(",") if x.strip()]
              if _a.seeds else None)
    main(_a.workers, _only, _seeds)
