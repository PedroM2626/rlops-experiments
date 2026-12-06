"""
run_multiseed_smw.py
====================
Multi-seed paired benchmark runner for NEAT (MarIO.lua) vs. Genetic Programming
(MarIO_GP.lua) on Super Mario World (Yoshi's Island 1, DP1.state), implementing
the N=5 independent seeds protocol from docs/comparison.md (Section 5.3).

For each seed:
  1. Writes `smw_seed.txt` into the BizHawk directory so Lua calls `math.randomseed(seed)`.
  2. Clears previous temporary pools/logs to guarantee independence across seeds.
  3. Runs NEAT and GP sequentially for `duration` seconds each at speedmode(600).
  4. Saves raw per-seed logs under `results_multiseed/`.
  5. Computes per-seed max fitness, final mean fitness, evaluations, generations,
     normalized AUC, and non-parametric statistical tests (Wilcoxon signed-rank
     and Mann-Whitney U) via scipy.stats.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from env_config import get_bizhawk_environment

REPO_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_DIR / "results_multiseed"
DOCS_DIR = REPO_DIR / "docs"

NEAT_LINE_RE = re.compile(
    r"Gen\s+(\d+)\s*\|\s*Species\s+(\d+)\s*\|\s*Genome\s+(\d+)\s*\|\s*Fitness\s+([-+]?\d+(?:\.\d+)?)\s*\|\s*MaxFit\s+([-+]?\d+(?:\.\d+)?)"
)
GP_LINE_RE = re.compile(
    r"Gen\s+(\d+)\s*\|\s*MaxF=([-+]?\d+(?:\.\d+)?)\s+MeanF=([-+]?\d+(?:\.\d+)?)\s+StdF=([-+]?\d+(?:\.\d+)?)\s+MeanSize=([-+]?\d+(?:\.\d+)?)\s+BestSize=(\d+)"
)


def parse_neat_log(text: str) -> dict:
    gens: dict[int, list[float]] = {}
    max_curve: list[float] = []
    best_so_far = float("-inf")
    n_evals = 0
    for line in text.splitlines():
        m = NEAT_LINE_RE.search(line)
        if not m:
            continue
        gen = int(m.group(1))
        fit = float(m.group(4))
        max_fit = float(m.group(5))
        n_evals += 1
        best_so_far = max(best_so_far, fit, max_fit)
        max_curve.append(best_so_far)
        gens.setdefault(gen, []).append(fit)

    if not max_curve:
        return {"n_evals": 0, "n_gens": 0, "max_fitness": float("nan"), "final_mean_fitness": float("nan"), "auc_norm": float("nan")}

    last_gen = max(gens)
    # Normalized AUC (mean of best-so-far curve over evaluations)
    auc_norm = float(np.mean(max_curve))
    return {
        "n_evals": n_evals,
        "n_gens": len(gens),
        "max_fitness": float(best_so_far),
        "final_mean_fitness": float(np.mean(gens[last_gen])),
        "auc_norm": auc_norm,
    }


def parse_gp_log(text: str, pop_size: int = 40) -> dict:
    gen_max: list[float] = []
    gen_mean: list[float] = []
    gen_best_size: list[int] = []
    for line in text.splitlines():
        m = GP_LINE_RE.search(line)
        if not m:
            continue
        gen_max.append(float(m.group(2)))
        gen_mean.append(float(m.group(3)))
        gen_best_size.append(int(m.group(6)))

    if not gen_max:
        return {"n_evals": 0, "n_gens": 0, "max_fitness": float("nan"), "final_mean_fitness": float("nan"), "auc_norm": float("nan"), "final_best_size": 0}

    running_max = np.maximum.accumulate(gen_max)
    return {
        "n_evals": len(gen_max) * pop_size,
        "n_gens": len(gen_max),
        "max_fitness": float(running_max[-1]),
        "final_mean_fitness": float(gen_mean[-1]),
        "auc_norm": float(np.mean(running_max)),
        "final_best_size": int(gen_best_size[-1]),
    }


def run_one(algo: str, seed: int, duration: int, env) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_log = OUT_DIR / f"{algo}_seed{seed}.txt"
    if out_log.exists() and out_log.stat().st_size > 0:
        print(f"[SMW] Skipping existing {out_log.name}", flush=True)
        return out_log

    script_name = "MarIO.lua" if algo == "neat" else "MarIO_GP.lua"
    log_name = "neat_training_results.txt" if algo == "neat" else "gp_training_results.txt"

    shutil.copy2(REPO_DIR / script_name, env.bizhawk_dir / script_name)
    # Write seed file for deterministic per-seed RNG
    (env.bizhawk_dir / "smw_seed.txt").write_text(f"{seed}\n", encoding="utf-8")

    # Clean stale logs/temp pools in BizHawk dir
    for stale in (log_name, "temp.pool", "temp_gp.gppool"):
        p = env.bizhawk_dir / stale
        if p.exists():
            p.unlink()

    cmd = list(env.exec_cmd) + [f"--lua={script_name}", str(env.rom_path)]
    print(f"[SMW] Running {algo.upper()} seed={seed} for {duration}s...", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(env.bizhawk_dir))
    t0 = time.time()
    try:
        while time.time() - t0 < duration:
            time.sleep(5)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    bz_log = env.bizhawk_dir / log_name
    if bz_log.exists():
        shutil.copy2(bz_log, out_log)
    else:
        out_log.write_text("", encoding="utf-8")
    return out_log


def summarize(seeds: list[int], duration: int) -> dict:
    neat_rows = {}
    gp_rows = {}
    for s in seeds:
        neat_text = (OUT_DIR / f"neat_seed{s}.txt").read_text(encoding="utf-8", errors="ignore")
        gp_text = (OUT_DIR / f"gp_seed{s}.txt").read_text(encoding="utf-8", errors="ignore")
        neat_rows[str(s)] = parse_neat_log(neat_text)
        gp_rows[str(s)] = parse_gp_log(gp_text)

    neat_max = np.array([neat_rows[str(s)]["max_fitness"] for s in seeds], dtype=float)
    gp_max = np.array([gp_rows[str(s)]["max_fitness"] for s in seeds], dtype=float)
    neat_auc = np.array([neat_rows[str(s)]["auc_norm"] for s in seeds], dtype=float)
    gp_auc = np.array([gp_rows[str(s)]["auc_norm"] for s in seeds], dtype=float)

    def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
        diff = a - b
        if np.allclose(diff, 0.0) or np.any(np.isnan(diff)):
            return {"stat": 0.0, "p_value": 1.0, "note": "identical_or_nan"}
        w = stats.wilcoxon(a, b, zero_method="wilcox")
        return {"stat": float(w.statistic), "p_value": float(w.pvalue)}

    def safe_mwu(a: np.ndarray, b: np.ndarray) -> dict:
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            return {"stat": float("nan"), "p_value": float("nan")}
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        return {"stat": float(u.statistic), "p_value": float(u.pvalue)}

    summary = {
        "seeds": seeds,
        "duration_seconds_per_run": duration,
        "neat": {
            "per_seed": neat_rows,
            "max_fitness_mean": float(np.nanmean(neat_max)),
            "max_fitness_std": float(np.nanstd(neat_max, ddof=1)) if len(seeds) > 1 else 0.0,
            "max_fitness_median": float(np.nanmedian(neat_max)),
            "auc_mean": float(np.nanmean(neat_auc)),
            "auc_std": float(np.nanstd(neat_auc, ddof=1)) if len(seeds) > 1 else 0.0,
        },
        "gp": {
            "per_seed": gp_rows,
            "max_fitness_mean": float(np.nanmean(gp_max)),
            "max_fitness_std": float(np.nanstd(gp_max, ddof=1)) if len(seeds) > 1 else 0.0,
            "max_fitness_median": float(np.nanmedian(gp_max)),
            "auc_mean": float(np.nanmean(gp_auc)),
            "auc_std": float(np.nanstd(gp_auc, ddof=1)) if len(seeds) > 1 else 0.0,
        },
        "tests": {
            "max_fitness_wilcoxon": safe_wilcoxon(neat_max, gp_max),
            "max_fitness_mannwhitney": safe_mwu(neat_max, gp_max),
            "auc_wilcoxon": safe_wilcoxon(neat_auc, gp_auc),
            "auc_mannwhitney": safe_mwu(neat_auc, gp_auc),
        },
    }
    (DOCS_DIR / "multiseed_smw_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# SMW Multi-Seed Paired Benchmark Summary ($N={len(seeds)}$, {duration}s/run)",
        "",
        "| Seed | NEAT MaxFit | NEAT AUC | NEAT Evals | GP MaxFit | GP AUC | GP Gens | GP BestSize |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for s in seeds:
        nr = neat_rows[str(s)]
        gr = gp_rows[str(s)]
        md.append(
            f"| {s} | {nr['max_fitness']:.1f} | {nr['auc_norm']:.1f} | {nr['n_evals']} | "
            f"{gr['max_fitness']:.1f} | {gr['auc_norm']:.1f} | {gr['n_gens']} | {gr.get('final_best_size', 0)} |"
        )
    md.extend([
        "",
        "## Aggregate Statistics",
        f"- **NEAT Max Fitness**: mean = {summary['neat']['max_fitness_mean']:.2f} ± {summary['neat']['max_fitness_std']:.2f} (median = {summary['neat']['max_fitness_median']:.1f})",
        f"- **GP Max Fitness**: mean = {summary['gp']['max_fitness_mean']:.2f} ± {summary['gp']['max_fitness_std']:.2f} (median = {summary['gp']['max_fitness_median']:.1f})",
        f"- **NEAT Normalized AUC**: mean = {summary['neat']['auc_mean']:.2f} ± {summary['neat']['auc_std']:.2f}",
        f"- **GP Normalized AUC**: mean = {summary['gp']['auc_mean']:.2f} ± {summary['gp']['auc_std']:.2f}",
        f"- **Wilcoxon signed-rank (MaxFit)**: stat = {summary['tests']['max_fitness_wilcoxon']['stat']}, p = {summary['tests']['max_fitness_wilcoxon']['p_value']:.4f}",
        f"- **Mann-Whitney U (MaxFit)**: stat = {summary['tests']['max_fitness_mannwhitney']['stat']}, p = {summary['tests']['max_fitness_mannwhitney']['p_value']:.4f}",
        f"- **Wilcoxon signed-rank (AUC)**: stat = {summary['tests']['auc_wilcoxon']['stat']}, p = {summary['tests']['auc_wilcoxon']['p_value']:.4f}",
    ])
    (DOCS_DIR / "multiseed_smw_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    ap.add_argument("--duration", type=int, default=180, help="Seconds per run (default: 180)")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if not args.summarize_only:
        env = get_bizhawk_environment()
        if not env.is_available:
            print(f"[ERROR] {env.message}")
            sys.exit(1)
        for s in args.seeds:
            run_one("neat", s, args.duration, env)
            run_one("gp", s, args.duration, env)

    summary = summarize(args.seeds, args.duration)
    print(json.dumps(summary["tests"], indent=2))


if __name__ == "__main__":
    main()
