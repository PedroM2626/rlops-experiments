"""Isolated BizHawk benchmark, paired by seed, using raw scores for both arms."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from env_config import get_bizhawk_environment
from prepare_level import STATE, prepare, sandbox

HERE = Path(__file__).resolve().parent
SCRIPTS = {"neat": "MarIO.lua", "gp": "MarIO_GP.lua"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_end(row):
    """Read legacy 11-field timeouts and new timer-backed 14-field outcomes."""
    if len(row) == 11 and row[10] == "timeout":
        return
    if len(row) != 14 or row[10] not in ("timeout", "goal"):
        raise ValueError("Unrecognized event schema")
    mode, state = map(int, row[8:10])
    level, previous, timer = map(int, row[11:14])
    if not all(0 <= b <= 255 for b in (mode, state, level, previous, timer)):
        raise ValueError("Invalid RAM byte")
    goal = row[10] == "goal"
    if goal and not (mode == 20 and state != 9 and level == 41 and previous and timer):
        raise ValueError("Unconfirmed goal")
    score = int(row[3]) - int(row[4]) / 2 + (1000 if goal else 0)
    if float(row[2]) != (score or -1):
        raise ValueError("Score disagrees with event")


def selected(rows):
    indices = range(len(rows))
    picks = {"best": max(indices, key=lambda i: float(rows[i][2])),
             "farthest": max(indices, key=lambda i: int(rows[i][3]))}
    clears = [i for i in indices if rows[i][10] == "goal"]
    if clears:
        picks["goal"] = max(clears, key=lambda i: float(rows[i][2]))
    return picks


def archive(work, data, algo, seed):
    with data.open() as stream:
        rows = list(csv.reader(stream))
    picks = selected(rows)
    individuals = {}
    for i in sorted(set(picks.values())):
        lines = (work / f"champion_{i+1}.txt").read_text(encoding="utf8").splitlines()
        masks, *policy = lines
        if len(bytes.fromhex(masks)) != int(rows[i][4]) or not policy:
            raise ValueError("Incomplete champion")
        individuals[str(i+1)] = dict(inputs=masks, policy=policy)
    payload = dict(algorithm=algo, seed=seed, goals=sum(r[10] == "goal" for r in rows),
                   picks={k: v+1 for k, v in picks.items()}, individuals=individuals)
    path = data.with_suffix(".champions.json")
    path.write_bytes(json.dumps(payload, indent=2).encode())
    return digest(path)


def events(path, start, duration):
    curve = []
    best = 0
    with path.open() as stream:
        for row in csv.reader(stream):
            validate_end(row)
            stamp, gen, raw, x, frames, end_x, end_y, jumps, mode, state, reason = row[:11]
            elapsed = int(stamp) - start
            score = float(raw)
            if not math.isfinite(score):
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
        if (info["sha256"] != digest(data) or
                info["champions_sha256"] != digest(data.with_suffix(".champions.json"))):
            raise ValueError(f"Modified log {data}")
        return events(data, info["start"], duration)

    shutil.copyfile(HERE / "trial.lua", work / "trial.lua")
    source = (HERE / script).read_text(encoding="utf8")
    (work / script).write_text(f"SMWArchive = true\nSMWTimeoutFrames = {threshold}\n" + source, encoding="utf8")
    (work / "smw_seed.txt").write_text(str(seed))
    for name in ("smw_events.csv", "temp.pool", "temp_gp.gppool"):
        (work / name).unlink(missing_ok=True)
    print(f"{algo} seed {seed} for {duration}s", flush=True)
    launch = {}
    if sys.platform == "win32":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 7  # SW_SHOWMINNOACTIVE
        launch["startupinfo"] = startup
    launched = time.time()
    start = int(launched)
    with subprocess.Popen([*cmd, "--lua=" + script, str(work / "Super Mario World (USA).sfc")],
                          cwd=work, **launch) as proc:
        try:
            deadline = time.monotonic() + max(0, duration - (time.time() - launched))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, duration)
                try:
                    proc.wait(timeout=min(remaining, 10))
                except subprocess.TimeoutExpired:
                    log = work / "smw_events.csv"
                    latest = log.stat().st_mtime if log.exists() else launched
                    if time.time() - latest > 120:
                        proc.kill()
                        raise RuntimeError(f"No recent evaluations: {algo} {seed}")
                    continue
                raise RuntimeError(f"BizHawk exited early ({proc.returncode})")
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    # Ignore any samples emitted after the budget during process shutdown.
    # An interrupted final write has no newline and is not a completed evaluation.
    with (work / "smw_events.csv").open() as stream, data.open("w", newline="") as target:
        for line in stream:
            if line.endswith("\n") and int(line.split(",", 1)[0]) <= start + duration:
                target.write(line)
    curve = events(data, start, duration)
    tmp = record.with_suffix(".tmp")
    checksum = archive(work, data, algo, seed)
    tmp.write_text(json.dumps(dict(start=start, sha256=digest(data), champions_sha256=checksum)))
    tmp.replace(record)
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    parser.add_argument("--timeout-frames", type=int, default=20,
                        help="Inactivity threshold before frame bonus (default 20)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true", help="Keep smoke tests in ignored runtime/")
    args = parser.parse_args()
    if not 1 <= args.workers <= len(args.seeds):
        parser.error("Use one worker per seed pair at most")
    if args.duration <= 0 or args.timeout_frames <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive duration, positive timeout and unique seeds")
    env = get_bizhawk_environment()
    if not env.is_available:
        raise RuntimeError(env.message)
    if not STATE.exists():
        prepare(env)
    exe = Path(env.exec_cmd[-1])
    config = dict(workers=args.workers, duration=args.duration, timeout_frames=args.timeout_frames, seeds=args.seeds, hashes={
        f.name: digest(f) for f in [exe, env.rom_path, STATE, Path(__file__), HERE / "prepare_level.py", HERE / "trial.lua",
                                    *(HERE / name for name in SCRIPTS.values())]})
    manifest = json.dumps(config, indent=2, sort_keys=True)
    folder = HERE / ("runtime" if args.pilot else "paired") / hashlib.sha256(manifest.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(manifest)
    print(folder, flush=True)

    def pair(item):
        i, seed = item
        result = {}
        for algo in list(SCRIPTS)[::1 if i % 2 == 0 else -1]:
            for path in (HERE / SCRIPTS[algo], HERE / "trial.lua", STATE):
                if digest(path) != config["hashes"][path.name]:
                    raise RuntimeError("Input changed while running")
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                cmd = sandbox(env, work)
                shutil.copy2(STATE, work / "DP1.state")
                result[f"{algo}_{seed}"] = run(
                    work, cmd, folder, algo, seed, args.duration, args.timeout_frames)
        return result

    curves = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(pair, enumerate(args.seeds)):
            curves.update(result)
    n = min(map(len, curves.values()))
    summary = dict(common_n=n, runs={key: metrics(c, n, args.duration) for key, c in curves.items()})
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(folder, summary)


if __name__ == "__main__":
    main()
