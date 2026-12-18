import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SMW = Path(__file__).resolve().parents[1] / "smw-evolutionary-agent"
sys.path.insert(0, str(SMW))
spec = importlib.util.spec_from_file_location("paired_smw", SMW / "benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class TestSMW(unittest.TestCase):
    def test_metrics(self):
        result = bench.metrics([(2, 2), (2, 3), (5, 10)], 2, 10)
        self.assertEqual(result["auc_eval"], 2.5)
        self.assertEqual(result["auc_seconds"], 5.9)

    def test_reject_bad_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            for text in ("", "100,0", "101,0,nan,128,25,128,352,0,20,0,timeout",
                         "110,0,10,128,25,128,352,0,20,0,timeout"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    bench.events(path, 100, 5)

    def test_published_summaries(self):
        for file in (SMW / "paired").glob("*/summary.json"):
            manifest = json.loads(file.with_name("manifest.json").read_text())
            summary = json.loads(file.read_text())
            duration = manifest["duration"]
            curves = {}
            for seed in manifest["seeds"]:
                for algo in bench.SCRIPTS:
                    name = f"{algo}_{seed}"
                    data = file.with_name(name + ".csv")
                    info = json.loads(data.with_suffix(".json").read_text())
                    self.assertEqual(bench.digest(data), info["sha256"])
                    curves[name] = bench.events(data, info["start"], duration)
            n = min(map(len, curves.values()))
            self.assertEqual(n, summary["common_n"])
            self.assertEqual(summary["runs"], {
                k: bench.metrics(c, n, duration) for k, c in curves.items()
            })
