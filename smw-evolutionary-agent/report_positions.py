"""Describe verified paired runs with observed positions, including partial generations."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmark import digest, events, metrics


def report(folder, horizon=None, common_n=None):
    config = json.loads((folder / "manifest.json").read_text())
    if "yi1.state" not in config["hashes"]:
        raise ValueError("Legacy savestate. Exclude from level comparisons.")
    duration = config["duration"]
    seconds = horizon or duration
    if not 0 < seconds <= duration:
        raise ValueError("Horizon outside recording")
    runs = {}
    for seed in config["seeds"]:
        for name in ("neat", "gp"):
            file = folder / f"{name}_{seed}.csv"
            info = json.loads(file.with_suffix(".json").read_text())
            if digest(file) != info["sha256"]:
                raise ValueError(f"Checksum mismatch: {file}")
            curve = events(file, info["start"], duration)
            with file.open() as stream:
                rows = list(csv.reader(stream))
            curve = [(t, v) for t, v in curve if t <= seconds]
            if not curve:
                raise ValueError("No observations at this horizon")
            runs[name, seed] = curve, rows[:len(curve)]
    n = min(len(curve) for curve, _ in runs.values())
    if common_n is not None:
        if not 0 < common_n <= n:
            raise ValueError("Common budget exceeds available observations")
        n = common_n
    table = []
    for (name, seed), (curve, rows) in runs.items():
        x = [int(r[3]) for r in rows]
        frames = [int(r[4]) for r in rows]
        table.append(dict(algorithm=name, seed=seed, horizon=seconds, common_n=n,
                          **metrics(curve, n, seconds), best_x=max(x),
                          best_x_common=max(x[:n]), advanced=sum(v > 16 for v in x),
                          median_frames=median(frames), longest=max(frames)))
    suffix = "" if common_n is None else f"_n{n}"
    dest = folder / f"positions_{seconds}s{suffix}.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for name in ("neat", "gp"):
        group = [row for row in table if row["algorithm"] == name]
        print(name, seconds, "n", n, "means", {key: round(mean(r[key] for r in group), 3)
              for key in ("evaluations", "best", "auc_eval", "auc_seconds", "best_x", "best_x_common")})
        print("advanced", sum(r["advanced"] for r in group), "of", sum(r["evaluations"] for r in group),
              "longest", max(r["longest"] for r in group))
    return table


def plot(table, target):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.5), layout="constrained")
    seeds = list(dict.fromkeys(row["seed"] for row in table))
    for ax, metric, title in zip(axes, ("best_x_common", "best_x"), (
        f"First {table[0]['common_n']} evaluations per run",
        f"Full {table[0]['horizon']}-second budget per run",
    )):
        for i, seed in enumerate(seeds):
            vals = [r[metric] for r in table if r["seed"] == seed]
            ax.plot([i-.11, i+.11], vals, color="#b4bdc9", linewidth=1.5, zorder=1)
        for name, dx, color, label in (("neat", -.11, "#18669b", "NEAT"), ("gp", .11, "#b0451a", "GP")):
            values = [r[metric] for r in table if r["algorithm"] == name]
            ax.scatter([i+dx for i in range(len(seeds))], values, color=color, s=44, label=label, zorder=3)
        ax.set_xticks(range(len(seeds)), seeds)
        ax.set(ylabel="Rightmost X (pixels)", ylim=(0, None))
        ax.set_title(title, loc="left", fontweight="bold", pad=13)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[1].set_xlabel("Training seed")
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def contrasts(table, target):
    """Exploratory paired sign-flip tests on ten seed pairs, with Holm correction."""
    from itertools import product
    metrics = ("best_x_common", "best_x", "auc_eval", "auc_seconds")
    pairs = {(r["algorithm"], r["seed"]): r for r in table}
    seeds = sorted({r["seed"] for r in table})
    if len(seeds) != 10:
        raise ValueError("This descriptive comparison requires the complete ten-pair protocol")
    results = []
    for key in metrics:
        a = [pairs["neat", seed][key] for seed in seeds]
        b = [pairs["gp", seed][key] for seed in seeds]
        diff = [x-y for x, y in zip(a, b)]
        extreme = sum(abs(sum(x*s for x, s in zip(diff, signs))) >= abs(sum(diff)) - 1e-9
                      for signs in product((-1, 1), repeat=len(diff)))
        results.append(dict(metric=key, neat_mean=mean(a), gp_mean=mean(b),
                            neat_median=median(a), gp_median=median(b),
                            mean_difference=mean(diff), p=extreme / 2**len(diff)))
    adjusted = 0
    for i, row in enumerate(sorted(results, key=lambda r: r["p"])):
        adjusted = max(adjusted, min(1, (len(results)-i) * row["p"]))
        row["holm_p"] = adjusted
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--common-n", type=int)
    parser.add_argument("--contrasts", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    data = report(args.folder, args.seconds, args.common_n)
    if args.contrasts:
        contrasts(data, args.contrasts)
    if args.plot:
        plot(data, args.plot)
