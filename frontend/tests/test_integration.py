"""Run from repository root: python -m unittest discover -s frontend/tests -v."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from frontend import server
from routing_engine import route_call

root = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def tearDown(self):
        self.client.close()

    def test_presets_match_router(self):
        for model, thresholds in server.MODEL_THRESHOLDS.items():
            cases = json.loads((root / "src" / f"{model}.json").read_text(encoding="utf8"))
            self.assertEqual(len(cases), 3)
            for index, item in enumerate(cases):
                with self.subTest(index=index, model=model):
                    result = item["result"]
                    self.assertEqual(result["emotion_model"], model)
                    self.assertTrue((root / "public" / "cases" / f"{index}.wav").stat().st_size > 44)
                    expected = route_call(result["emotion_prediction"], result["transcript"],
                                          thresholds["medium"], thresholds["high"])
                    self.assertEqual(result["routing"], expected)
                    for point in item["points"]:
                        self.assertAlmostEqual(sum(point["values"].values()), 1, places=4)

    def test_empty_audio_and_type(self):
        for path in ("/api/analyze", "/api/transcribe"):
            response = self.client.post(path, files={"audio": ("test.txt", b"bad")})
            self.assertEqual(response.status_code, 415)
        with patch.object(server, "features", return_value={"asr": True}):
            response = self.client.post("/api/transcribe", files={"audio": ("test.wav", b"")})
            self.assertEqual(response.status_code, 400)

    def test_transcript_and_cleanup(self):
        with patch.object(server, "features", return_value={"asr": True}), \
             patch.object(server, "transcribe", return_value="退款") as recognize:
            response = self.client.post("/api/transcribe", files={"audio": ("test.wav", b"RIFF")})
            self.assertEqual(response.json(), {"transcript": "退款"})
            self.assertFalse(recognize.call_args.args[0].exists())

    def test_stream_protocol(self):
        headers = {"origin": "http://localhost:5173"}
        with patch.object(server, "segment", return_value={"transcript": "您好"}) as segment:
            with self.client.websocket_connect("/api/stream?model=cnn&asr=false", headers=headers) as ws:
                ws.send_bytes(b"RIFFtest")
                self.assertEqual(ws.receive_json(), {"transcript": "您好"})
                segment.assert_called_once_with(b"RIFFtest", "cnn", False)
                ws.send_bytes(b"wrong")
                with self.assertRaises(WebSocketDisconnect) as closed:
                    ws.receive_json()
                self.assertEqual(closed.exception.code, 1003)

    def test_stream_rejects_foreign_site(self):
        with self.assertRaises(WebSocketDisconnect) as closed:
            with self.client.websocket_connect("/api/stream", headers={"origin": "https://example.org"}):
                self.fail("unrelated origin was accepted")
        self.assertEqual(closed.exception.code, 1008)


if __name__ == "__main__":
    unittest.main()
