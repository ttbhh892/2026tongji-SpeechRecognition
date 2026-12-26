"""File-backed restart and atomic-write regressions, isolated from the demo DB."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from backend.database.database import Database
from backend.services.queue_manager import QueueConflict, QueueManager
from backend.services.session_manager import SessionManager


def evidence(key):
    return dict(call_id=key, source="测试", emotion_model="zh_svm", emotion="angry",
                confidence=.9, transcript="退款", points=[])


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "db.sqlite3"
        self.db = Database(self.path)

    def test_restart_and_lookup(self):
        sessions = SessionManager(db=self.db)
        key = sessions.start("zh_svm", "upload")
        pending = sessions.start("zh_svm", "stream")
        result = dict(transcript="退款", emotion_model="zh_svm", emotion_prediction=dict(
            duration_sec=4, emotion="neutral", confidence=1, audio_path="private.wav",
            probabilities=dict(neutral=1, sad=0, angry=0, fearful=0)))
        result = sessions.append(key, "zh_svm", "upload", 1, result)
        sessions.snapshot(key, finish=True)
        self.db.summary(key, result)
        db = Database(self.path)
        self.assertEqual(db.detail(pending)["status"], "interrupted")
        detail = db.detail(key)
        self.assertEqual(detail["status"], "ended")
        self.assertEqual(detail["segments"][0]["transcript"], "退款")
        self.assertNotIn("audio_path", detail["prediction"])
        self.assertEqual([e["event"] for e in detail["events"]], ["segment", "analysis"])
        self.assertEqual(db.history(1, 0, "退款")["total"], 1)
        self.assertEqual(db.history(1, 1, "")["items"][0]["call_id"], key)

    def test_restore_queue_and_events(self):
        with patch("backend.services.queue_manager.time", return_value=1000):
            queue = QueueManager(db=self.db)
            ticket = queue.join(evidence("a"))
            busy = queue.join(evidence("b"))
            queue.accept(busy["id"], "A")
            queue.remove(queue.join(evidence("c"))["id"])
        with patch("backend.services.queue_manager.time", return_value=1150):
            restored = QueueManager(db=Database(self.path))
        snap = restored.snapshot()
        self.assertEqual(snap["waiting"][0]["id"], ticket["id"])
        self.assertEqual(snap["waiting"][0]["result"]["routing"]["wait_seconds"], 150)
        self.assertEqual(snap["counts"]["priority_queue"], 1)
        self.assertEqual(snap["serving"][0]["agent"], "A")
        self.assertEqual(snap["serving"][0]["result"]["routing"]["wait_seconds"], 0)
        restored.snapshot()
        self.assertEqual([e["event"] for e in self.db.detail("a")["events"]], ["joined", "rerouted"])
        with self.assertRaises(QueueConflict):
            restored.join(evidence("c"))
        restored.remove(busy["id"], "A")
        self.assertFalse(QueueManager(db=Database(self.path)).snapshot()["serving"])
        self.assertEqual(self.db.detail("b")["queue"]["state"], "finished")
        self.assertEqual(self.db.history(2, 0, ticket["id"])["total"], 1)

    def test_rollback_keeps_memory_consistent(self):
        queue = QueueManager(db=self.db)
        ticket = queue.join(evidence("a"))
        with patch.object(self.db, "record", side_effect=sqlite3.OperationalError("full")):
            with self.assertRaises(sqlite3.OperationalError):
                queue.accept(ticket["id"], "A")
        self.assertEqual(self.db.detail("a")["queue"]["state"], "waiting")
        self.assertFalse(queue.snapshot()["serving"])
