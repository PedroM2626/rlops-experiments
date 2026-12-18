"""Isolated BizHawk benchmark, paired by seed, using raw scores for both arms."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from env_config import get_bizhawk_environment
from prepare_level import STATE, prepare, sandbox

HERE = Path(__file__).resolve().parent
SCRIPTS = {"neat": "MarIO.lua", "gp": "MarIO_GP.lua"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(path, start, duration):
    curve = []
    best = 0
    with path.open() as stream:
        for row in csv.reader(stream):
            stamp, gen, raw, x, frames, end_x, end_y, jumps, mode, state, reason = row
            elapsed = int(stamp) - start
            score = float(raw)
            if not math.isfinite(score) or reason != "timeout":
                raise ValueError("Invalid observation")
            if min(int(gen), int(x), int(frames), int(jumps), int(mode), int(state)) < 0:
                raise ValueError("Negative counter")
            int(end_x), int(end_y)
            if not (curve[-1][0] if curve else 0) <= elapsed <= duration:
                raise ValueError("Time outside run or non-monotone")
            best = max(best, score)
            curve.append((elapsed, best))
    if not curve:
        raise ValueError("No completed evaluations")
    return curve


def metrics(curve, n, duration):
    area = sum(score * (end - t) for (t, score), (end, _) in
               zip(curve, curve[1:] + [(duration, 0)]))
    return dict(evaluations=len(curve), best=curve[-1][1],
                auc_eval=sum(score for _, score in curve[:n]) / n,
                auc_seconds=area / duration)


def run(work, cmd, folder, algo, seed, duration, threshold):
    script = SCRIPTS[algo]
    stem = folder / f"{algo}_{seed}"
    record, data = stem.with_suffix(".json"), stem.with_suffix(".csv")
    if record.exists():
        info = json.loads(record.read_text())
        if info["sha256"] != digest(data):
            raise ValueError(f"Modified log {data}")
        return events(data, info["start"], duration)

    source = (HERE / script).read_text(encoding="utf8")
    (work / script).write_text(f"SMWTimeoutFrames = {threshold}\n" + source, encoding="utf8")
    (work / "smw_seed.txt").write_text(str(seed))
    for name in ("smw_events.csv", "temp.pool", "temp_gp.gppool"):
        (work / name).unlink(missing_ok=True)
    print(f"{algo} seed {seed} for {duration}s", flush=True)
    launched = time.time()
    start = int(launched)
    with subprocess.Popen([*cmd, "--lua=" + script, str(work / "Super Mario World (USA).sfc")],
                          cwd=work) as proc:
        try:
            proc.wait(timeout=max(0, launched + duration - time.time()))
            raise RuntimeError(f"BizHawk exited early ({proc.returncode})")
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    # Ignore any samples emitted after the budget during process shutdown.
    with (work / "smw_events.csv").open() as stream, data.open("w", newline="") as target:
        for row in csv.reader(stream):
            if int(row[0]) <= start + duration:
                target.write(",".join(row) + "\n")
    curve = events(data, start, duration)
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(start=start, sha256=digest(data))))
    tmp.replace(record)
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    parser.add_argument("--timeout-frames", type=int, default=20,
                        help="Inactivity threshold before frame bonus (default 20)")
    args = parser.parse_args()
    if args.duration <= 0 or args.timeout_frames <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive duration, positive timeout and unique seeds")
    env = get_bizhawk_environment()
    if not env.is_available:
        raise RuntimeError(env.message)
    if not STATE.exists():
        prepare(env)
    exe = Path(env.exec_cmd[-1])
    config = dict(duration=args.duration, timeout_frames=args.timeout_frames, seeds=args.seeds, hashes={
        f.name: digest(f) for f in [exe, env.rom_path, STATE, Path(__file__), HERE / "prepare_level.py",
                                    *(HERE / name for name in SCRIPTS.values())]})
    manifest = json.dumps(config, indent=2, sort_keys=True)
    folder = HERE / "paired" / hashlib.sha256(manifest.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(manifest)
    curves = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd = sandbox(env, work)
        shutil.copy2(STATE, work / "DP1.state")
        for i, seed in enumerate(args.seeds):
            for algo in list(SCRIPTS)[::1 if i % 2 == 0 else -1]:
                if digest(HERE / SCRIPTS[algo]) != config["hashes"][SCRIPTS[algo]]:
                    raise RuntimeError("Controller changed while running")
                curves[f"{algo}_{seed}"] = run(
                    work, cmd, folder, algo, seed, args.duration, args.timeout_frames)
    n = min(map(len, curves.values()))
    summary = dict(common_n=n, runs={key: metrics(c, n, args.duration) for key, c in curves.items()})
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(folder, summary)


if __name__ == "__main__":
    main()
