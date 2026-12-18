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
        for directory in ("results", "results_cartpole50k"):
            source = STUDY / directory / "tables"
            args = [] if directory == "results" else ["--env", "CartPole-v1"]
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "tables"
                dest.mkdir()
                for path in source.glob("eval_rewards_*.csv"):
                    shutil.copy(path, dest)
                subprocess.run([sys.executable, "analyze.py", *args], cwd=STUDY,
                               env=dict(os.environ, PPO_RESULTS_DIR=tmp), check=True)
                for path in source.glob("contrasts_*"):
                    self.assertEqual(path.read_text(encoding="utf8"),
                                     (dest / path.name).read_text(encoding="utf8"))
