"""Exercise two dashboard clients against a single FastAPI application."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import api
from backend.services.queue_manager import QueueManager

ORIGIN = {"origin": "http://localhost:5173"}
BODY = dict(call_id="call-001", emotion_model="zh_svm", emotion="neutral", confidence=.92, transcript="投诉")


class QueueApiTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, EMOROUTE_DB=os.path.join(folder, "test.sqlite3")))
        self.client = self.enterContext(TestClient(api.app))
        self.enterContext(patch.object(api, "queue_manager", QueueManager(clock=lambda: self.now, db=api.database)))

    def test_two_clients(self):
        with (self.client.websocket_connect("/api/queue/stream", headers=ORIGIN) as first,
              self.client.websocket_connect("/api/queue/stream", headers=ORIGIN) as second):
            for ws in [first, second]:
                self.assertFalse(ws.receive_json()["waiting"])
            joined = self.client.post("/api/queue/join", json=BODY).json()
            path = "/api/queue/" + joined["id"]
            for ws in [first, second]:
                self.assertEqual(ws.receive_json()["waiting"][0]["id"], joined["id"])
            self.now = 90
            change = self.client.put(path, json={**BODY, "transcript": "不想投诉"})
            self.assertEqual(change.status_code, 200)
            for ws in [first, second]:
                state = ws.receive_json()
                self.assertEqual(state["counts"]["standard_queue"], 1)
                self.assertEqual(state["waiting"][0]["result"]["routing"]["wait_seconds"], 90)
            self.assertEqual(self.client.post(path + "/accept", json={"agent": "A"}).status_code, 200)
            self.assertEqual(self.client.post(path + "/accept", json={"agent": "B"}).status_code, 409)
            for ws in [first, second]:
                state = ws.receive_json()
                self.assertEqual(state["serving"][0]["agent"], "A")
                self.assertFalse(state["waiting"])
            self.assertEqual(self.client.post(path + "/finish", json={"agent": "A"}).status_code, 200)
            for ws in [first, second]:
                self.assertFalse(ws.receive_json()["serving"])
        self.assertFalse(api.queue_watchers)

    def test_reconnect_and_cancel(self):
        item = self.client.post("/api/queue/join", json={**BODY, "wait_seconds": 9999}).json()
        self.assertEqual(item["result"]["routing"]["wait_seconds"], 0)
        with self.client.websocket_connect("/api/queue/stream", headers=ORIGIN) as ws:
            self.assertEqual(ws.receive_json(), self.client.get("/api/queue").json())
        path = "/api/queue/" + item["id"]
        self.assertEqual(self.client.delete(path).status_code, 200)
        self.assertEqual(self.client.delete(path).status_code, 404)
        self.assertFalse(self.client.get("/api/queue").json()["waiting"])

    def test_validation(self):
        for extra in ({"call_id": ""}, {"confidence": 1.1}, {"emotion_model": "unknown"},
                      {"points": [{"time": 0, "values": {}}]}):
            self.assertEqual(self.client.post("/api/queue/join", json={**BODY, **extra}).status_code, 422)
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/api/queue/stream", headers={"origin": "https://example.org"}):
                self.fail("foreign origin accepted")
