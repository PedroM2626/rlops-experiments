"""Run jump_probe.lua on the benchmark state, isolated from user saves."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import argparse
from prepare_level import HERE, STATE, get_bizhawk_environment, sandbox

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--state-check", action="store_true")
    group.add_argument("--goal-check", action="store_true")
    args = parser.parse_args()
    probe = "goal_probe" if args.goal_check else "state_probe" if args.state_check else "jump_probe"
    lines = {"goal_probe": 6, "state_probe": 181, "jump_probe": 69}[probe]
    env = get_bizhawk_environment()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd = sandbox(env, work)
        if args.goal_check:
            shutil.copy2(HERE / "trial.lua", work)
        shutil.copyfile(STATE if args.goal_check else env.state_path, work / "DP1.state")
        shutil.copy2(HERE / f"{probe}.lua", work)
        result = work / f"{probe}.csv"
        with subprocess.Popen([*cmd, f"--lua={probe}.lua",
                               str(work / env.rom_path.name)], cwd=work) as proc:
            try:
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline and proc.poll() is None:
                    if result.exists() and len(result.read_text().splitlines()) == lines:
                        break
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    proc.kill()
        if not result.exists() or len(result.read_text().splitlines()) != lines:
            raise RuntimeError("Incomplete diagnostic")
        (HERE / "docs" / result.name).write_bytes(result.read_text().encode())
