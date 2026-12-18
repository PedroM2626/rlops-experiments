"""Generate a verified local state without changing the emulator installation."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from env_config import get_bizhawk_environment

HERE = Path(__file__).resolve().parent
STATE = HERE / "runtime" / "yi1.state"


def sandbox(env, work):
    exe = Path(env.exec_cmd[-1])
    for src in env.bizhawk_dir.iterdir():
        if src.is_dir() and src.name in ("dll", "gamedb", "Firmware", "Shaders", "Lua"):
            shutil.copytree(src, work / src.name)
        elif src.is_file() and (src in (exe, env.rom_path)
                                or src.suffix in (".config", ".dll") or src.name == "defctrl.json"):
            shutil.copy2(src, work)
    return [*env.exec_cmd[:-1], str(work / exe.name)]


def prepare(env):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd = sandbox(env, work)
        shutil.copy2(HERE / "prepare_level.lua", work)
        marker = work / "level_ready.txt"
        with subprocess.Popen([*cmd, "--lua=prepare_level.lua", str(work / env.rom_path.name)],
                              cwd=work) as proc:
            try:
                deadline = time.monotonic() + 150
                while time.monotonic() < deadline and proc.poll() is None:
                    if marker.exists() and marker.read_text() == "41":
                        break
                    time.sleep(.5)
                else:
                    raise RuntimeError("Failed to enter Yoshi's Island 1")
            finally:
                if proc.poll() is None:
                    proc.kill()
        state = work / "DP1.state"
        if state.stat().st_size < 10000:
            raise ValueError("Incomplete savestate")
        STATE.parent.mkdir(exist_ok=True)
        shutil.copyfile(state, STATE.with_suffix(".tmp"))
        STATE.with_suffix(".tmp").replace(STATE)
        print("Verified Yoshi's Island 1", STATE)


if __name__ == "__main__":
    prepare(get_bizhawk_environment())
