import unittest
from unittest.mock import patch

from backend.algorithms.emotion_trend import analyze_trend, emotion_risk
from backend.services.session_manager import CallConflict, SessionManager


class TrendTests(unittest.TestCase):
    def test_patterns(self):
        for samples, expected in [
            ([], "insufficient"), ([0, 1], "insufficient"),
            ([0, 0, 0.01], "stable"), ([0, 0.35, 1, 1], "worsening"),
            ([1, 1, 0.35, 0], "improving"), ([0, 1, 0, 0], "fluctuating"),
            ([0, 0, 1], "fluctuating"), ([0.9, 0.9, 0.9], "persistent"),
            ([1, 0, 0, 0, 0, 0], "stable"),
        ]:
            with self.subTest(samples=samples):
                self.assertEqual(analyze_trend(samples)["state"], expected)

    def test_scores(self):
        self.assertEqual(emotion_risk(dict(neutral=.5, sad=0, angry=.3, fearful=.2)), 0.0)
        self.assertEqual(analyze_trend([0, 0, 1])["score"], .5)
        self.assertEqual(analyze_trend([1]*8)["window_size"], 5)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.manager = SessionManager(capacity=2, max_segments=2)
        self.key = self.manager.start("zh_svm", "stream")
        self.result = dict(transcript="你好", emotion_prediction=dict(
            duration_sec=4, emotion="neutral", confidence=1,
            probabilities=dict(neutral=1, sad=0, angry=0, fearful=0)))

    def append(self, number):
        return self.manager.append(self.key, "zh_svm", "stream", number, self.result)

    def test_isolation_and_order(self):
        other = self.manager.start("zh_svm", "stream")
        self.assertEqual(self.append(1)["end_sec"], 4)
        with self.assertRaises(CallConflict):
            self.append(1)
        self.assertEqual(self.append(2)["end_sec"], 8)
        with self.assertRaises(CallConflict):
            self.append(3)
        self.assertEqual(self.manager.snapshot(other)["segments"], [])
        self.assertEqual(self.manager.snapshot(self.key)["segments"][1]["start_sec"], 4)

    def test_end_and_capacity(self):
        self.manager.start("zh_svm", "stream")
        with self.assertRaises(CallConflict):
            self.manager.start("zh_svm", "stream")
        ended = self.manager.snapshot(self.key, True)
        self.assertEqual(ended, self.manager.snapshot(self.key, True))
        with self.assertRaises(CallConflict):
            self.append(1)
        self.manager.start("zh_svm", "stream")
        with self.assertRaises(KeyError):
            self.manager.snapshot(self.key)

    def test_expiry(self):
        with patch("backend.services.session_manager.monotonic", return_value=float("inf")):
            with self.assertRaises(KeyError):
                self.manager.snapshot(self.key)
