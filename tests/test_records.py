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
