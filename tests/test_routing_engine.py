"""Unit tests for explainable routing rules."""

import unittest

from routing_engine import route_call


class RoutingEngineTests(unittest.TestCase):
    def prediction(self, emotion: str, confidence: float) -> dict:
        return {"emotion": emotion, "confidence": confidence}

    def test_high_confidence_angry_routes_to_senior(self):
        result = route_call(self.prediction("angry", 0.91))
        self.assertEqual(result["route"], "senior_agent")

    def test_medium_fearful_routes_to_priority(self):
        result = route_call(self.prediction("fearful", 0.45))
        self.assertEqual(result["route"], "priority_queue")

    def test_critical_keyword_overrides_neutral_emotion(self):
        result = route_call(self.prediction("neutral", 0.92), "我的账户可能被盗了，需要报警")
        self.assertEqual(result["route"], "senior_agent")
        self.assertIn("被盗", result["keyword_hits"]["critical"])

    def test_low_confidence_is_flagged(self):
        result = route_call(self.prediction("sad", 0.35))
        self.assertEqual(result["route"], "standard_queue")
        self.assertTrue(result["low_confidence"])


if __name__ == "__main__":
    unittest.main()
