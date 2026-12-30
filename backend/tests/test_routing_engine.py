"""Regression cases for semantic evidence and confidence gates."""
import unittest

from backend.algorithms.route_call import MODEL_THRESHOLDS
from backend.algorithms.routing_engine import route_call
from backend.algorithms.semantic_risk import analyze_text


def route(emotion, confidence, text="", model="zh_svm"):
    limits = MODEL_THRESHOLDS[model]
    return route_call({"emotion": emotion, "confidence": confidence}, text,
                      limits["medium"], limits["high"])


class RoutingEngineTests(unittest.TestCase):
    def test_gate_boundaries_for_each_model(self):
        for model, thresholds in MODEL_THRESHOLDS.items():
            for confidence, level, queue in (
                (thresholds["medium"] - .001, "low", "manual_review"),
                (thresholds["medium"], "medium", "attention_queue"),
                (thresholds["high"] - .001, "medium", "attention_queue"),
                (thresholds["high"], "high", "attention_queue"),
            ):
                with self.subTest(model=model, confidence=confidence):
                    r = route("angry", confidence, model=model)
                    self.assertEqual((r["confidence_level"], r["route"]), (level, queue))
                    self.assertEqual(r["low_confidence"], level == "low")
                    self.assertEqual(r["acoustic_risk"], confidence if level == "high" else 0)

    def test_conflicting_signals(self):
        for confidence, expected in [(0.32, "manual_review"), (0.45, "priority_queue"),
                                     (0.91, "priority_queue")]:
            r = route("neutral", confidence, "我的账户可能被盗了，需要报警")
            self.assertEqual(r["route"], expected)
            self.assertTrue(r["urgent"])
            self.assertEqual(r["routing_score"], 1)
            self.assertIn("被盗", r["keyword_hits"]["critical"])

    def test_medium_complaint_cannot_auto_upgrade(self):
        self.assertEqual(route("fearful", .45, "我要投诉")["route"], "attention_queue")

    def test_high_confidence_routes(self):
        for emotion, text, expected in [
            ("neutral", "套餐怎么续费", "standard_queue"),
            ("neutral", "我要投诉", "priority_queue"),
            ("neutral", "请问退款进度", "attention_queue"),
            ("sad", "", "attention_queue"),
            ("fearful", "", "attention_queue"),
        ]:
            self.assertEqual(route(emotion, .9, text)["route"], expected)

    def test_invalid_thresholds_and_prediction(self):
        with self.assertRaises(ValueError):
            route_call({"emotion": "neutral", "confidence": .5}, "", .7, .6)
        with self.assertRaises(ValueError):
            route("angry", float("nan"))


class FusionTests(unittest.TestCase):
    angry = {"emotion": "angry", "confidence": .9}

    def test_four_signals_and_wait_escalation(self):
        from backend.algorithms.emotion_trend import analyze_trend
        trend = analyze_trend([.1, .2, .3])
        early = route_call(self.angry, "退款", trend=trend)
        self.assertEqual(early["contributions"], {
            "emotion": .315, "semantic": .1225, "trend": .076667, "waiting": 0})
        self.assertEqual(early["route"], "priority_queue")
        initial = route_call(self.angry, "退款")
        self.assertEqual(initial["route"], "attention_queue")
        late = route_call(self.angry, "退款", wait_seconds=150)
        self.assertEqual(late["route"], "priority_queue")
        self.assertAlmostEqual(late["routing_score"], .4875)
        self.assertEqual(late["contributions"]["waiting"], .05)

    def test_wait_cap_and_invalid_time(self):
        neutral = {"emotion": "neutral", "confidence": .9}
        for wait in (300, 900):
            r = route_call(neutral, wait_seconds=wait)
            self.assertEqual(r["routing_score"], .1)
            self.assertEqual(r["route"], "attention_queue")
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                route_call(self.angry, wait_seconds=invalid)

    def test_trend_requires_history_and_distinguishes_direction(self):
        from backend.algorithms.emotion_trend import analyze_trend
        for history, expected in [([1, 1], 0), ([.6, .8, 1], 1), ([1, .8, .6], .366667)]:
            r = route_call(self.angry, trend=analyze_trend(history))
            self.assertEqual(r["trend_risk"], expected)

    def test_gate_cannot_be_bypassed_by_history_and_wait(self):
        from backend.algorithms.emotion_trend import analyze_trend
        for confidence, queue in [(.3, "manual_review"), (.45, "attention_queue")]:
            r = route_call({"emotion": "angry", "confidence": confidence}, "投诉退款",
                           trend=analyze_trend([1, 1, 1]), wait_seconds=300)
            self.assertEqual(r["route"], queue)
            self.assertEqual(r["trend_risk"], 0)
            self.assertEqual(r["acoustic_risk"], 0)


class SemanticTests(unittest.TestCase):
    def test_direct_denials(self):
        for text in ("我不是要投诉，只是想问进度", "不需要退款", "没有被盗", "我想取消投诉",
                     "no fraud", "我没有申请退款", "我不打算举报"):
            self.assertEqual(analyze_text(text)["text_risk"], 0, text)

    def test_occurrence_scope(self):
        text = "我不想投诉，但现在必须投诉"
        result = analyze_text(text)
        self.assertEqual(result["keyword_spans"], [[text.rindex("投诉"), len(text)]])
        self.assertEqual(result["text_risk"], .7)

    def test_suspicion_and_unauthorized_payments(self):
        for text in ("这笔钱不是我花的", "是不是诈骗", "有没有被盗", "非本人交易", "银行卡被盗刷"):
            self.assertEqual(analyze_text(text)["text_risk"], 1, text)

    def test_multiple_categories_and_repetition(self):
        text = "退款退款，已经等了两天，到底还要等多久"
        result = analyze_text(text)
        self.assertEqual(result["keyword_hits"]["refund"], ["退款"])
        self.assertEqual(result["keyword_hits"]["waiting"], ["等了两天"])
        self.assertTrue(result["keyword_hits"]["questioning"])
        self.assertEqual(result["text_risk"], 1)
        self.assertEqual(analyze_text("退款退款")["text_risk"], .35)

    def test_english_and_empty(self):
        self.assertEqual(analyze_text("REFUND")["text_risk"], .35)
        for text in (None, "", "managerial", "complainant"):
            self.assertEqual(analyze_text(text)["text_risk"], 0)
