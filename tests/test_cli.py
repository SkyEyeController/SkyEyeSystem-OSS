"""Check the source entry points from a clean working directory."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SRC = Path(__file__).resolve().parents[1] / "src"


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name)

    def run_cli(self, script, *args, success=True):
        result = subprocess.run(
            [sys.executable, "-S", str(SRC / script), *args],
            cwd=self.cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0 if success else 2, result.stderr)
        return result

    def test_demo_summary_and_log(self):
        output = self.run_cli("run_demo.py", "--json")
        data = json.loads(output.stdout)
        self.assertTrue(data["verification_ok"])
        self.assertEqual(len(data["epoch_observations"]), 4)
        observations = data["query_observations"]
        self.assertEqual(sum(data["query_counts"].values()), len(observations))
        self.assertEqual(data["metrics"]["total_queries"], len(observations))
        self.assertEqual(observations[-1]["covered_epochs"], [1, 2, 3, 4])
        self.assertEqual(observations[-1]["aggregate_value"], 19402.0)
        self.assertTrue((self.cwd / "logs" / "demo.log").is_file())

    def test_benchmark_writes_summary_and_aggregate_without_touching_demo_log(self):
        logs = self.cwd / "logs"
        logs.mkdir()
        demo_log = logs / "demo.log"
        demo_log.write_text("previous run", encoding="utf-8")
        self.run_cli(
            "run_benchmark.py", "--strategy", "adaptive", "--chain-profile", "local",
            "--epochs", "2", "--repeat", "2", "--save-csv", "--save-json",
        )
        data = json.loads(next(logs.glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(len(data), 2)
        self.assertTrue(all(row["verification_ok"] for row in data))
        with next(logs.glob("*_summary.csv")).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(row["total_queries"]) for row in rows], [11, 11])
        with next(logs.glob("*_aggregate.csv")).open(encoding="utf-8", newline="") as f:
            aggregate = list(csv.DictReader(f))
        self.assertEqual([row["repeats"] for row in aggregate], ["2"])
        self.assertEqual(demo_log.read_text(encoding="utf-8"), "previous run")

    def test_correctness_experiment_checks_real_mutations(self):
        self.run_cli("run_chapter5_experiments.py", "--experiment", "correctness", "--no-plot")
        output = next((self.cwd / "logs" / "chapter5").glob("*_correctness_*.csv"))
        with output.open(encoding="utf-8", newline="") as f:
            rows = {row["attack_type"]: row for row in csv.DictReader(f)}
        self.assertEqual(rows["normal_result"]["verifier_result"], "accept")
        self.assertEqual(rows["metadata_tamper"]["verifier_result"], "reject")
        self.assertTrue(all(row["matches_expected"] == "True" for row in rows.values()), rows)

    def test_help_and_invalid_options_create_no_files(self):
        for name in ("run_demo.py", "run_benchmark.py", "plot_benchmark.py"):
            with self.subTest(script=name):
                self.run_cli(name, "--help")
        for option, value in (("--repeat", "0"), ("--epochs", "0"), ("--suite-workers", "-1")):
            with self.subTest(option=option):
                process = self.run_cli("run_benchmark.py", option, value, success=False)
                self.assertIn(option, process.stderr)
        self.assertFalse((self.cwd / "logs").exists())
