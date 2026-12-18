"""Run jump_probe.lua on the benchmark state, isolated from user saves."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import argparse
from prepare_level import HERE, get_bizhawk_environment, sandbox

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-check", action="store_true")
    check = parser.parse_args().state_check
    probe = "state_probe" if check else "jump_probe"
    lines = 181 if check else 69
    env = get_bizhawk_environment()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd = sandbox(env, work)
        shutil.copyfile(env.state_path, work / "DP1.state")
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
        shutil.copyfile(result, HERE / "docs" / result.name)
