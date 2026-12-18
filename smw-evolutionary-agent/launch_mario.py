"""
launch_mario.py
===============
Cross-platform autonomous launch pipeline for Super Mario World with evolutionary agents.
Supports NEAT (MarIO.lua) and Genetic Programming (MarIO_GP.lua) on Windows, Linux, and macOS.

Autonomous execution flow:
  1. Integrity validation of the ROM and of the BizHawk emulator binaries.
  2. Compatibility check of the 'runtime/yi1.state' savestate (native BizHawk format).
     If it is missing or incompatible, run the deterministic Lua bootstrap
     to navigate the SMW menus and save the state at the exact level-start frame.
  3. Direct launch of BizHawk with the selected evolutionary script (--lua=MarIO.lua or --lua=MarIO_GP.lua).

Usage:
  python launch_mario.py                  # Start MarI/O (NEAT)
  python launch_mario.py --gp             # Start MarI/O Genetic Programming
  python launch_mario.py --reboot-state   # Force runtime/yi1.state regeneration
  python launch_mario.py --bizhawk-dir /path/to/bizhawk  # Custom BizHawk directory
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from env_config import BizHawkEnvironment, get_bizhawk_environment

REPO_DIR = Path(__file__).resolve().parent
ROM_SHA1_USA = "6b47bb75d16514b6a476aa0c73a683a2a4c18765"


def log(msg: str):
    print(f"[SMW-AGENT] {msg}")


def check_rom_and_binaries(env: BizHawkEnvironment) -> bool:
    """Validate and synchronize the ROM and scripts into the BizHawk directory."""
    if not env.is_available:
        log(f"ERROR: {env.message}")
        return False

    # Copy the ROM from the repository to BizHawk if needed
    rom_src = REPO_DIR / "Super Mario World (USA).sfc"
    if not env.rom_path.exists() and rom_src.exists():
        env.bizhawk_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rom_src, env.rom_path)
        log(f"ROM copied to {env.bizhawk_dir}")

    if not env.rom_path.exists():
        log(f"ERROR: ROM not found at {env.rom_path}")
        return False

    # Validate SHA-1
    sha1 = hashlib.sha1(env.rom_path.read_bytes()).hexdigest()
    if sha1 == ROM_SHA1_USA:
        log("ROM verified successfully (SHA-1 matches the official USA dump).")
    else:
        log(f"WARNING: ROM SHA-1 ({sha1}) differs from expected ({ROM_SHA1_USA}).")

    return True


def install_agent(env, name, reboot=False, speed=600, timeout_frames=20):
    """Point the interactive controller at the verified state, preserving DP1.state."""
    from prepare_level import STATE, prepare
    if reboot or not STATE.is_file():
        prepare(env)
    shutil.copy2(REPO_DIR / "trial.lua", env.bizhawk_dir / "trial.lua")
    script = (REPO_DIR / name).read_text(encoding="utf8")
    state_path = STATE.resolve().as_posix()
    if "]]" in state_path:
        raise ValueError("Unsupported Lua path delimiter")
    if speed <= 0 or timeout_frames <= 0:
        raise ValueError("Speed and timeout must be positive")
    script = f"SMWSpeed = {speed}\nSMWTimeoutFrames = {timeout_frames}\n" + script
    # Keep pool names relative. Only the SMW savestate lookup changes.
    script = script.replace("savestate.load(Filename, true)",
                            f'savestate.load(Filename == "DP1.state" and [[{state_path}]] or Filename, true)')
    (env.bizhawk_dir / name).write_text(script, encoding="utf8")


def launch_agent(env: BizHawkEnvironment, use_gp: bool = False):
    """Run BizHawk with the selected evolutionary agent."""
    script_name = "MarIO_GP.lua" if use_gp else "MarIO.lua"
    script_path = env.bizhawk_dir / script_name
    algo_name = "Genetic Programming (Interpretable Symbolic Tree)" if use_gp else "NEAT (Evolving Neural Topology)"

    log(f"Starting emulation with {algo_name}...")
    log(f"Platform:   {env.platform}")
    log(f"Command:    {' '.join(env.exec_cmd)}")
    log(f"Script:     {script_name}")
    log(f"ROM:        {env.rom_path.name}")
    log("The emulator will open now. Watch the agent evolve in its window.")

    cmd = list(env.exec_cmd) + [f"--lua={script_name}", str(env.rom_path)]
    proc = subprocess.Popen(cmd, cwd=str(env.bizhawk_dir))

    try:
        proc.wait()
    except KeyboardInterrupt:
        log("Interrupt requested by the user. Closing BizHawk...")
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()

    log("Emulation session finished.")


def main():
    parser = argparse.ArgumentParser(
        description="Cross-platform autonomous launcher for the Super Mario World evolutionary agent (NEAT / GP)"
    )
    parser.add_argument(
        "--gp",
        action="store_true",
        help="Run the Genetic Programming approach (MarIO_GP.lua)"
    )
    parser.add_argument(
        "--reboot-state",
        action="store_true",
        help="Regenerate the Yoshi's Island 1 savestate even if it already exists"
    )
    parser.add_argument(
        "--bizhawk-dir",
        type=str,
        default=None,
        help="Custom path to the BizHawk directory (defaults to auto-detection / BIZHAWK_HOME)"
    )
    parser.add_argument(
        "--bizhawk-bin",
        type=str,
        default=None,
        help="Custom path to the BizHawk executable (EmuHawk.exe, EmuHawkMono.sh, or bizhawk)"
    )
    parser.add_argument("--speed", type=int, default=600, help="Emulation percentage (100 for normal speed)")
    parser.add_argument("--timeout-frames", type=int, default=20)
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  SUPER MARIO WORLD - AUTONOMOUS EVOLUTIONARY AGENT")
    print("=" * 65 + "\n")

    env = get_bizhawk_environment(custom_dir=args.bizhawk_dir, custom_bin=args.bizhawk_bin)

    if not check_rom_and_binaries(env):
        sys.exit(1)

    install_agent(env, "MarIO_GP.lua" if args.gp else "MarIO.lua", args.reboot_state, args.speed, args.timeout_frames)
    launch_agent(env, use_gp=args.gp)


if __name__ == "__main__":
    main()
