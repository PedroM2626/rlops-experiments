"""Historical analysis only. AUC units differ. Use benchmark.py for new runs."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats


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


def summarize(seeds: list[int], duration: int) -> dict:
    neat_rows = {}
    gp_rows = {}
    for s in seeds:
        neat_text = (OUT_DIR / f"neat_seed{s}.txt").read_text(encoding="utf-8", errors="ignore")
        gp_text = (OUT_DIR / f"gp_seed{s}.txt").read_text(encoding="utf-8", errors="ignore")
        neat_rows[str(s)] = parse_neat_log(neat_text)
        gp_rows[str(s)] = parse_gp_log(gp_text)

    if not all(row["n_evals"] for row in [*neat_rows.values(), *gp_rows.values()]):
        raise ValueError("Empty or unrecognized historical log")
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
        "warning": "Historical AUC uses different sampling units. Do not compare AUC.",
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
        "Historical AUC uses different sampling units. Do not compare AUC or interpret its tests.",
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


if __name__ == "__main__":
    if "--summarize-only" not in sys.argv:
        from benchmark import main
        main()
        sys.exit(0)
    ap = argparse.ArgumentParser(description="Reproduce only the archived 180s summary")
    ap.add_argument("--summarize-only", action="store_true", required=True)
    ap.parse_args()
    summarize([42, 101, 202, 303, 404], 180)
