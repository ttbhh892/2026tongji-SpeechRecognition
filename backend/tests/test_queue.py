"""Queue lifecycle, clock, routing and concurrency regression tests."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from backend.services.queue_manager import QueueConflict, QueueManager


def evidence(key, text="", emotion="neutral", confidence=.9):
    return dict(call_id=key, source="测试", emotion_model="zh_svm", emotion=emotion,
                confidence=confidence, transcript=text, points=[])


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.q = QueueManager(clock=lambda: self.now)

    def test_priority_and_tie_breaking(self):
        for data in [evidence("a"), evidence("b"), evidence("c", "退款"),
                     evidence("d", "投诉"), evidence("e", confidence=.3),
                     evidence("f", "被盗", confidence=.3)]:
            self.q.join(data)
        state = self.q.snapshot()
        self.assertEqual([r["call_id"] for r in state["waiting"]], list("fdecab"))
        self.assertEqual(state["counts"], dict(standard_queue=2, attention_queue=1,
                                                priority_queue=1, manual_review=2))

    def test_elapsed_wait_and_correction(self):
        item = self.q.join(evidence("a", "退款", "angry"))
        self.assertEqual(item["result"]["routing"]["route"], "attention_queue")
        self.now = 150
        updated = self.q.snapshot()["waiting"][0]
        self.assertEqual(updated["result"]["routing"]["route"], "priority_queue")
        fixed = self.q.join(evidence("a"), update_id=item["id"])
        self.assertEqual(fixed["since"], item["since"])
        self.assertEqual(fixed["result"]["routing"]["route"], "standard_queue")
        self.assertEqual(fixed["result"]["routing"]["wait_seconds"], 150)
        self.now = 300
        self.assertEqual(self.q.snapshot()["counts"]["attention_queue"], 1)

    def test_retry_cancel_and_capacity(self):
        q = QueueManager(capacity=1)
        original = q.join(evidence("a"))
        self.assertEqual(original["id"], q.join(evidence("a"))["id"])
        with self.assertRaises(QueueConflict):
            q.join(evidence("b"))
        with self.assertRaises(QueueConflict):
            q.join(evidence("a", "投诉"))
        self.assertEqual(q.remove(original["id"])["status"], "cancelled")
        with self.assertRaises(QueueConflict):
            q.join(evidence("a"))
        q.join(evidence("b"))

    def test_concurrent_agents_and_frozen_wait(self):
        key = self.q.join(evidence("a"))["id"]
        other = self.q.join(evidence("b"))["id"]
        self.now = 30
        barrier = Barrier(2)

        def attempt(agent):
            barrier.wait(timeout=5)
            try:
                return self.q.accept(key, agent)["agent"]
            except QueueConflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, ["first", "second"]))
        self.assertEqual(results.count(None), 1)
        winner = next(a for a in results if a)
        self.now = 360
        self.assertEqual(self.q.snapshot()["serving"][0]["result"]["routing"]["wait_seconds"], 30)
        with self.assertRaises(QueueConflict):
            self.q.accept(other, winner)
        with self.assertRaises(QueueConflict):
            self.q.remove(key, "stranger")
        with self.assertRaises(QueueConflict):
            self.q.remove(key)
        with self.assertRaises(QueueConflict):
            self.q.join(evidence("a"), update_id=key)
        self.assertEqual(self.q.remove(key, winner)["status"], "finished")
        self.q.accept(other, winner)
        self.assertFalse(self.q.snapshot()["waiting"])
