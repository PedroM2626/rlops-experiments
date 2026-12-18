"""Check tracked records, including reproducibility of published contrasts."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "ppo-empirical-studies" / "02_factorial_attribution"


class Records(unittest.TestCase):
    def test_python_sources(self):
        files = subprocess.check_output(["git", "ls-files", "-z", "*.py"], cwd=ROOT)
        for name in filter(None, files.decode().split(chr(0))):
            with self.subTest(name=name):
                compile((ROOT / name).read_bytes(), name, "exec")

    def test_records(self):
        files = subprocess.check_output(
            ["git", "ls-files", "-z", "*.json", "*.csv"], cwd=ROOT
        ).decode().split(chr(0))
        for name in filter(None, files):
            with self.subTest(name=name), (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
                if name.endswith(".json"):
                    json.load(f, parse_constant=self.fail)
                else:
                    rows = csv.reader(f, strict=True)
                    width = len(next(rows))
                    self.assertGreater(width, 0)
                    for row in rows:
                        self.assertEqual(len(row), width, rows.line_num)

    def test_reproduce_contrasts(self):
        for source in STUDY.glob("results*/**/tables"):
            inputs = sorted(source.glob("eval_rewards_*.csv"))
            if not inputs:
                continue
            args = [] if len(inputs) == 2 else ["--env", inputs[0].stem.removeprefix("eval_rewards_")]
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "tables"
                dest.mkdir()
                for path in source.glob("eval_rewards_*.csv"):
                    shutil.copy(path, dest)
                subprocess.run([sys.executable, "analyze.py", *args], cwd=STUDY,
                               env=dict(os.environ, PPO_RESULTS_DIR=tmp, PPO_GAE_MODE="legacy"), check=True)
                for path in source.glob("contrasts_*"):
                    self.assertEqual(path.read_text(encoding="utf8"),
                                     (dest / path.name).read_text(encoding="utf8"))


    def test_force_study(self):
        data = json.loads((ROOT / "evolutionary-strategies/results/force_robustness.json").read_text())
        expected = {(method, seed) for method in ("SimpleGA", "OpenAI-ES") for seed in range(10)}
        self.assertEqual(len(data["runs"]), len(expected))
        self.assertEqual({(r["algorithm"], r["seed"]) for r in data["runs"]}, expected)
        for row in data["runs"]:
            self.assertTrue(0 < row["active_steps"] <= 3200 * 500)
            self.assertGreater(row["train_seconds"], 0)
            self.assertEqual(set(row["returns"]), {"8.0", "10.0", "12.0"})
            for scores in row["returns"].values():
                self.assertEqual(len(scores), 100)
                self.assertTrue(all(0 < score <= 500 for score in scores))

    def test_canonical_coverage(self):
        arms = {"sb3_torch", "cleanrl_torch", "cleanrl_sb3mode_torch", "jax_cleanrl", "jax_sb3"}
        expected = {f"{arm}__seed{seed}" for arm in arms for seed in range(10)}
        matrices = sorted(STUDY.glob("results*/canonical/tables/eval_rewards_*.csv"))
        self.assertEqual({m.name for m in matrices}, {"eval_rewards_CartPole-v1.csv",
                                                     "eval_rewards_LunarLander-v3.csv"})
        for matrix in matrices:
            env = matrix.stem.removeprefix("eval_rewards_")
            with matrix.open() as stream:
                reader = csv.reader(stream)
                self.assertEqual(set(next(reader)), expected)
                self.assertEqual(len(list(reader)), 100)
            for col in expected:
                arm, seed = col.split("__seed")
                file = matrix.parents[1] / "meta" / f"{arm}_{env}_seed{seed}.json"
                meta = json.loads(file.read_text())
                self.assertEqual((meta["variant"], meta["seed"], meta["env"]), (arm, int(seed), env))
                curve = matrix.parents[1] / "curves" / (file.stem + ".csv")
                with curve.open() as stream:
                    last_step = int(list(csv.reader(stream))[-1][0])
                budget = meta["total_timesteps"]
                # SB3 logs at fixed intervals, including 983-step intervals for CartPole.
                interval = min(2048, budget // 50) if arm == "sb3_torch" else 2048
                self.assertEqual(last_step, budget // interval * interval)
                self.assertEqual(meta["gae_mode"], "library" if arm == "sb3_torch" else "canonical")
                self.assertEqual(meta["total_timesteps"], {"CartPole-v1": 49152,
                                                          "LunarLander-v3": 999424}[env])
