import csv
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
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

    def test_verified_positions(self):
        for table in (SMW / "paired").glob("*/positions_*.csv"):
            manifest = json.loads(table.with_name("manifest.json").read_text())
            self.assertIn("yi1.state", manifest["hashes"])
            with table.open() as stream:
                runs = list(csv.DictReader(stream))
            self.assertEqual(len(runs), 2 * len(manifest["seeds"]))
            for run in runs:
                path = table.with_name(f"{run['algorithm']}_{run['seed']}.csv")
                start = json.loads(path.with_suffix(".json").read_text())["start"]
                with path.open() as stream:
                    rows = [r for r in csv.reader(stream) if int(r[0]) - start <= int(run["horizon"])]
                xs = [int(r[3]) for r in rows]
                self.assertGreaterEqual(len(xs), int(run["common_n"]))
                self.assertEqual(len(xs), int(run["evaluations"]))
                self.assertEqual(max(xs), int(run["best_x"]))
                self.assertEqual(max(xs[:int(run["common_n"])]), int(run["best_x_common"]))
                self.assertEqual(sum(x > 16 for x in xs), int(run["advanced"]))

    def test_reproduce_180s_contrasts(self):
        folder = SMW / "paired/c1432af2338b12ac"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            import shutil
            for path in folder.iterdir():
                if path.name != "contrasts.csv":
                    shutil.copy(path, dest)
            out = dest / "contrasts.csv"
            subprocess.run([sys.executable, str(SMW / "report_positions.py"), str(dest),
                            "--contrasts", str(out)], check=True, capture_output=True)
            self.assertEqual(out.read_text(), (folder / out.name).read_text())
