"""A fresh application lifespan reopens the same temporary SQLite file."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import api


class HistoryTests(unittest.TestCase):
    def test_history_after_restart(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, EMOROUTE_DB=os.path.join(folder, "test.sqlite3")))
        with TestClient(api.app) as client:
            key = client.post("/api/calls?model=zh_svm").json()["call_id"]
            audio = {"audio": ("test.wav", b"audio")}
            form = {"emotion_model": "zh_svm", "transcript": "我要退款"}
            prediction = dict(duration_sec=4, emotion="neutral", confidence=1,
                              probabilities=dict(neutral=1, sad=0, angry=0, fearful=0))
            with patch("backend.algorithms.predict_emotion_zh.predict_emotion_zh", return_value=prediction):
                r = client.post("/api/analyze", files=audio, data={**form, "call_id": key, "segment_id": 1})
                self.assertEqual(r.status_code, 200)
                client.post(f"/api/calls/{key}/end")
                r = client.post("/api/analyze", files=audio, data={**form, "summary_id": key})
                self.assertEqual(r.json()["call_id"], key)
                standalone = client.post("/api/analyze", files=audio, data={**form, "transcript": "续费"})
                self.assertNotEqual(standalone.json()["call_id"], key)
            ticket = client.post("/api/queue/join", json={**form, "call_id": key, "emotion": "neutral",
                                                          "confidence": 1}).json()["id"]

        with TestClient(api.app) as client:
            self.assertEqual(client.get("/api/queue").json()["waiting"][0]["id"], ticket)
            self.assertEqual(client.get("/api/history").json()["total"], 2)
            self.assertEqual(client.get("/api/history", params={"q": "退款"}).json()["total"], 1)
            record = client.get(f"/api/history/{key}").json()
            self.assertEqual([event["event"] for event in record["events"]], ["segment", "analysis", "joined"])
            self.assertEqual(record["transcript"], "我要退款")
            self.assertEqual(client.get("/api/history/missing").status_code, 404)
            self.assertEqual(client.get("/api/history?limit=101").status_code, 422)
