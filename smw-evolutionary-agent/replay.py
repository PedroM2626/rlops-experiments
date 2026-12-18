"""Replay one champion visually, or verify all saved input sequences in BizHawk."""
import argparse
import hashlib
import zipfile
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from benchmark import HERE, STATE, digest, get_bizhawk_environment, sandbox, selected, validate_end


def state_identity(path):
    # ZIP modification times can change while every emulated byte stays identical.
    with zipfile.ZipFile(path) as archive:
        return {name: hashlib.sha256(archive.read(name)).hexdigest()
                for name in sorted(archive.namelist())}


def check_state(folder, path, original_hash, verify):
    identity = folder / "state_identity.json"
    if digest(path) == original_hash:
        if verify:
            identity.write_bytes(json.dumps(state_identity(path), indent=2).encode())
    elif not identity.exists() or state_identity(path) != json.loads(identity.read_text()):
        raise ValueError("Different state contents. Regenerate with prepare_level.py.")


def entries(folder, name, pick=None):
    path = folder / (name + ".champions.json")
    data = folder / (name + ".csv")
    info = json.loads((folder / (name + ".json")).read_text())
    if digest(path) != info["champions_sha256"] or digest(data) != info["sha256"]:
        raise ValueError(f"Changed archive: {name}")
    archive = json.loads(path.read_text())
    with data.open() as stream:
        rows = list(csv.reader(stream))
    if archive["goals"] != sum(row[10] == "goal" for row in rows):
        raise ValueError(f"Goal count mismatch: {name}")
    picks = {k: i+1 for k, i in selected(rows).items()}
    if archive["picks"] != picks or name != f"{archive['algorithm']}_{archive['seed']}":
        raise ValueError(f"Wrong checkpoint selection: {name}")
    if pick and pick not in picks:
        raise ValueError(f"No {pick} for {name}")
    for index in sorted({picks[pick]} if pick else set(picks.values())):
        row = rows[index-1]
        validate_end(row)
        item = archive["individuals"][str(index)]
        masks = item["inputs"]
        if not item["policy"] or len(masks) != 2 * int(row[4]) or bytes.fromhex(masks).hex() != masks:
            raise ValueError("Invalid controller masks or policy")
        yield name, index, masks, row[3:7] + row[8:]


def replay(folder, names, speed, pick, verify):
    config = json.loads((folder / "manifest.json").read_text())
    env = get_bizhawk_environment()
    if not env.is_available:
        raise RuntimeError(env.message)
    check_state(folder, STATE, config["hashes"]["yi1.state"], verify)
    for path in (env.rom_path, Path(env.exec_cmd[-1]), HERE / "trial.lua"):
        if digest(path) != config["hashes"][path.name]:
            raise ValueError(f"Different replay input: {path.name}")
    targets = [entry for name in names for entry in entries(folder, name, pick)]
    if not targets:
        raise ValueError("No champions selected")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd = sandbox(env, work)
        for filename in ("replay.lua", "trial.lua"):
            shutil.copy2(HERE / filename, work)
        shutil.copy2(STATE, work / "DP1.state")
        (work / "replay.txt").write_text(str(speed) + "\n" + "".join(t[2]+"\n" for t in targets))
        with subprocess.Popen([*cmd, "--lua=replay.lua", str(work / env.rom_path.name)], cwd=work) as proc:
            try:
                deadline = time.monotonic() + 90 + sum(len(t[2]) for t in targets) * 3 / min(speed, 100)
                while not (work / "verified.done").exists():
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Incomplete playback")
                    time.sleep(.25)
                if not verify:
                    time.sleep(8 if targets[-1][3][6] == "goal" else 2)
            finally:
                if proc.poll() is None:
                    proc.kill()
        with (work / "verified.csv").open() as stream:
            observed = list(csv.reader(stream))
    if len(observed) != len(targets):
        raise ValueError("Incomplete verification")
    report = []
    for (name, index, _, expected), actual in zip(targets, observed):
        if expected != actual:
            raise ValueError(f"{name} #{index}: expected {expected}, replayed {actual}")
        report.append([name, index, *actual])
    if verify:
        with (folder / "verified.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow("run evaluation x_max frames end_x end_y mode state reason level prior timer".split())
            writer.writerows(report)
    print(f"Matched {len(report)} recorded evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--run", default="neat_42")
    parser.add_argument("--pick", choices=["best","farthest","goal"], default="best")
    parser.add_argument("--speed", type=int)
    args = parser.parse_args()
    if args.speed is not None and not 1 <= args.speed <= 600:
        parser.error("Use speed from 1 to 600 percent")
    config = json.loads((args.folder / "manifest.json").read_text())
    runs = [f"{a}_{s}" for s in config["seeds"] for a in ("neat","gp")]
    if not args.verify and args.run not in runs:
        parser.error("Run absent from manifest")
    replay(args.folder, runs if args.verify else [args.run], args.speed or (600 if args.verify else 100),
           None if args.verify else args.pick, args.verify)
