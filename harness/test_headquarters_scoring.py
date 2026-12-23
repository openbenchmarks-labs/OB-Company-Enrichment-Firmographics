import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from harness.run import cmd_grade
from judge.grader import grade_hq


class HeadquartersScoringTest(unittest.TestCase):
    def test_missing_answer_is_wrong_for_a_known_headquarters(self):
        self.assertEqual(grade_hq("Berlin, DE", None), "wrong")

    def test_non_place_headquarters_is_excluded_for_every_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = root / "tasks.jsonl"
            runs = root / "runs"
            runs.mkdir()
            tasks.write_text(json.dumps({
                "domain": "example.org",
                "hq": "bundesweit, DE",
                "founded_year": 2000,
            }) + "\n", encoding="utf-8")
            for setup, hq in (("with-hq", "Berlin, DE"), ("without-hq", None)):
                (runs / f"{setup}.jsonl").write_text(json.dumps({
                    "domain": "example.org",
                    "status": "ok",
                    "hq": hq,
                    "founded_year": 2000,
                }) + "\n", encoding="utf-8")

            with redirect_stdout(StringIO()):
                self.assertEqual(cmd_grade(tasks, runs, ["with-hq", "without-hq"], workers=1), 0)
            graded = json.loads((runs / "graded.json").read_text(encoding="utf-8"))

        for run in graded["runs"]:
            with self.subTest(setup=run["provider_slug"]):
                metrics = {metric["metric_name"]: metric for metric in run["metrics"]}
                self.assertNotIn("reference_correct_hq_location", metrics)
                self.assertEqual(metrics["correct_field_yield_pct"]["metric_value"], 100.0)
