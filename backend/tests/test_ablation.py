"""Check denominators, policy parity, saved results and sensitivity sweeps."""
import json
import unittest

from backend.experiments.evaluate_ablation import ROOT, evaluate, experiment, metrics, read_csv, public_proxy, noise_summary
from backend.algorithms.emotion_trend import analyze_trend
from backend.algorithms.routing_engine import route_call


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_csv(ROOT / "data/routing_scenarios.csv")

    def test_review_not_counted_as_automatic_success(self):
        labels = [{"priority": value} for value in "1100"]
        result = metrics(labels, ["manual_review", "priority_queue", "priority_queue", "standard_queue"])
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["false_rate"], .5)
        self.assertEqual(result["review_rate"], .25)

    def test_full_policy_matches_live_router(self):
        for row in self.rows:
            trend = analyze_trend([float(x) for x in row["history"].split()])
            live = route_call(row, row["transcript"], trend=trend, wait_seconds=float(row["wait_seconds"]))
            self.assertEqual(evaluate(row), live["route"])

    def test_channel_isolation(self):
        ordinary = self.rows[0]
        self.assertEqual(evaluate({**ordinary, "transcript": "被盗"}, "A"), "standard_queue")
        self.assertEqual(evaluate({**ordinary, "emotion": "angry"}, "B"), "standard_queue")
        self.assertEqual(evaluate({**ordinary, "confidence": ".30"}, "E"), "manual_review")

    def test_sweeps_and_reproducibility(self):
        path = ROOT / "results/routing"
        saved = json.loads((path / "ablation.json").read_text(encoding="utf8"))
        report, details = experiment(self.rows)
        for key in report:
            self.assertEqual(report[key], saved[key])
        self.assertEqual(details, read_csv(path / "ablation_decisions.csv"))
        self.assertEqual(saved["proxy"], public_proxy())
        if (path / "noise.csv").exists():
            self.assertEqual(saved["noise"], noise_summary(read_csv(path / "noise.csv")))
        for metric in ("tp", "fp"):
            values = [r[metric] for r in report["thresholds"]]
            self.assertEqual(values, sorted(values, reverse=True))
        reviews = [r["reviews"] for r in report["gates"]]
        self.assertEqual(reviews, sorted(reviews))

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            experiment(self.rows + self.rows[:1])
