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

    def test_goal_requires_timer_evidence(self):
        row = "100,4,2240.0,1740,1000,1740,352,6,20,0,goal,41,255,254".split(",")
        bench.validate_end(row)
        for field, bad in ((2, "1240"), (8, "14"), (9, "9"), (11, "40"),
                           (12, "0"), (13, "0"), (13, "256")):
            invalid = row.copy()
            invalid[field] = bad
            with self.assertRaises(ValueError):
                bench.validate_end(invalid)
        with self.assertRaises(ValueError):
            bench.validate_end(row[:11])
        bench.validate_end("100,4,4500.0,5000,1000,5000,352,6,20,0,timeout,41,0,0".split(","))

    def test_hour_replays(self):
        from replay import entries
        from report_positions import goal_summary
        folder = SMW / "paired/dac10c134ec04477"
        config = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(config["duration"], 3600)
        self.assertEqual(len(set(config["seeds"])), 10)
        self.assertEqual(bench.digest(SMW / "trial.lua"), config["hashes"]["trial.lua"])
        expected = []
        for seed in config["seeds"]:
            for algo in ("neat", "gp"):
                run = f"{algo}_{seed}"
                for name, index, _, outcome in entries(folder, run):
                    expected.append([name, str(index), *outcome])
        with (folder / "verified.csv").open() as stream:
            self.assertEqual(list(csv.reader(stream))[1:], expected)
        for horizon in (900, 1800, 3600):
            with (folder / f"positions_{horizon}s.csv").open() as stream:
                table = list(csv.DictReader(stream))
            for row in table:
                for key in ("seed", "goals", "horizon"):
                    row[key] = int(row[key])
                name = f"{row['algorithm']}_{row['seed']}"
                with (folder / f"{name}.csv").open() as stream:
                    rows = list(csv.reader(stream))[:int(row["evaluations"])]
                self.assertTrue(all(len(r) == 14 for r in rows))
                self.assertEqual(row["goals"], sum(r[10] == "goal" for r in rows))
            summary = json.loads((folder / f"goals_{horizon}s.json").read_text())
            self.assertEqual(goal_summary(table), summary)

    def test_paired_goals(self):
        from report_positions import goal_summary
        def make(pairs):
            return [dict(horizon=60, seed=i, algorithm=algo, goals=g)
                    for i, pair in enumerate(pairs)
                    for algo, g in zip(("neat", "gp"), pair)]
        self.assertIsNone(goal_summary(make([(3, 5), (0, 0)]))["exact_mcnemar_p"])
        result = goal_summary(make([(5, 1), (0, 0), (100, 0), (1, 0), (1, 0)]))
        self.assertEqual(result["exact_mcnemar_p"], 0.25)
        self.assertEqual(result["neat_only"], [2, 3, 4])
        self.assertEqual(result["both"], [0])
        self.assertEqual(result["neat_goals"], 107)
        with self.assertRaises(ValueError):
            goal_summary(make([(0, 1)])[:-1])

    def test_champion_archive(self):
        from replay import entries
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder / "neat_42.csv"
            file.write_text("100,0,19.0,20,2,20,352,0,20,0,timeout,41,0,0\n"
                            "101,0,18.0,21,6,21,352,0,20,0,timeout,41,0,0\n")
            for i, frames in [(1, 2), (2, 6)]:
                (folder / f"champion_{i}.txt").write_text("80"*frames+"\n170\n1 2 0.2 3 1\n")
            checksum = bench.archive(folder, file, "neat", 42)
            file.with_suffix(".json").write_text(json.dumps({
                "sha256": bench.digest(file), "champions_sha256": checksum}))
            self.assertEqual(next(entries(folder, "neat_42", "best"))[1], 1)
            self.assertEqual(next(entries(folder, "neat_42", "farthest"))[1], 2)
            with self.assertRaises(ValueError):
                list(entries(folder, "neat_42", "goal"))
            file.with_suffix(".champions.json").write_text("{}")
            with self.assertRaises(ValueError):
                list(entries(folder, "neat_42"))

    def test_repacked_state(self):
        from replay import check_state
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "test.state"
            def write(content, year):
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr(zipfile.ZipInfo("Core.bin", (year, 1, 1, 0, 0, 0)), content)
            write(b"initial", 2022)
            fingerprint = bench.digest(path)
            check_state(root, path, fingerprint, True)
            write(b"initial", 2024)
            check_state(root, path, fingerprint, False)
            write(b"changed", 2024)
            with self.assertRaises(ValueError):
                check_state(root, path, fingerprint, False)
