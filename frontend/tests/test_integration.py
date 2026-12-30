"""Run from repository root: python -m unittest discover -s frontend/tests -v."""
import io
import json
import wave
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import api
from backend.algorithms.emotion_trend import analyze_trend, emotion_risk
from frontend import server
from backend.algorithms.routing_engine import route_call

root = Path(__file__).resolve().parents[1]


def prediction(anger):
    return {"transcript": "您好", "emotion_prediction": {
        "probabilities": dict(neutral=1-anger, sad=0, angry=anger, fearful=0),
        "duration_sec": 4, "emotion": "angry" if anger > .5 else "neutral",
        "confidence": max(anger, 1-anger),
    }}


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def tearDown(self):
        self.client.close()

    def test_presets_match_router(self):
        for model in api.MODEL_THRESHOLDS:
            thresholds = api.MODEL_THRESHOLDS[model]
            cases = json.loads((root / "src" / f"{model}.json").read_text(encoding="utf8"))
            self.assertEqual(len(cases), 3)
            for index, item in enumerate(cases):
                with self.subTest(index=index, model=model):
                    result = item["result"]
                    self.assertEqual(result["emotion_model"], model)
                    self.assertTrue((root / "public" / "cases" / f"{index}.wav").stat().st_size > 44)
                    trend = analyze_trend([emotion_risk(p["values"]) for p in item["points"]])
                    expected = route_call(result["emotion_prediction"], result["transcript"],
                                          thresholds["medium"], thresholds["high"], trend=trend)
                    self.assertEqual(result["routing"], expected)
                    if model == "zh_svm" and item["title"] == "套餐续费咨询":
                        self.assertEqual(expected["route"], "standard_queue")
                    for point in item["points"]:
                        self.assertAlmostEqual(sum(point["values"].values()), 1, places=4)

    def test_empty_audio_and_type(self):
        for path in ("/api/analyze", "/api/transcribe"):
            response = self.client.post(path, files={"audio": ("test.txt", b"bad")})
            self.assertEqual(response.status_code, 415)
        with patch.object(api.asr_service, "available", return_value=True):
            response = self.client.post("/api/transcribe", files={"audio": ("test.wav", b"")})
            self.assertEqual(response.status_code, 400)

    def test_transcript_and_cleanup(self):
        with patch.object(api.asr_service, "available", return_value=True), \
             patch.object(api.asr_service, "transcribe", return_value="退款") as recognize:
            response = self.client.post("/api/transcribe", files={"audio": ("test.wav", b"RIFF")})
            self.assertEqual(response.json(), {"transcript": "退款"})
            self.assertFalse(recognize.call_args.args[0].exists())

    def test_main_backend(self):
        self.assertIs(server.app, api.app)
        with patch.object(api.asr_service, "available", return_value=False):
            self.assertEqual(self.client.get("/api/features").json(), {"asr": False, "stream": True})
            response = self.client.post("/api/transcribe", files={"audio": ("test.wav", b"audio")})
            self.assertEqual(response.status_code, 503)

    def test_analyze_opt_in_and_manual_override(self):
        with (patch.object(api.asr_service, "available", return_value=True),
              patch.object(api.asr_service, "transcribe", return_value="退款") as recognize,
              patch.object(api, "analyze_recording", return_value={}) as analyze):
            for form, expected in [({}, ""), ({"asr": "true"}, "退款"),
                                   ({"asr": "true", "transcript": "人工校正"}, "人工校正")]:
                response = self.client.post("/api/analyze", data=form, files={"audio": ("a.wav", b"audio")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(analyze.call_args.args[1], expected)
            recognize.assert_called_once()

    def test_chinese_default_and_explicit_selection(self):
        health = self.client.get("/api/health").json()
        self.assertEqual(health["default_model"], "zh_svm")
        for fields in ({}, {"emotion_model": "zh_svm"}):
            with self.subTest(form=fields), patch(
                "backend.algorithms.predict_emotion_zh.predict_emotion_zh",
                return_value=prediction(.58)["emotion_prediction"],
            ) as predict:
                response = self.client.post("/api/analyze", data=fields,
                                            files={"audio": ("call.wav", b"audio")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["emotion_model"], "zh_svm")
                self.assertEqual(predict.call_args.kwargs["high_threshold"], .65)
                self.assertEqual(predict.call_args.kwargs["model_path"], api.MODEL_PATHS["zh_svm"])

    def test_routing_gate_in_analysis_response(self):
        with patch("backend.algorithms.predict_emotion_zh.predict_emotion_zh", return_value={"emotion": "neutral", "confidence": .32}):
            response = self.client.post("/api/analyze", files={"audio": ("call.wav", b"audio")},
                                        data={"emotion_model": "zh_svm", "transcript": "我不想投诉，账户被盗了"})
        self.assertEqual(response.status_code, 200)
        routing = response.json()["routing"]
        self.assertEqual(routing["route"], "manual_review")
        self.assertTrue(routing["urgent"])
        self.assertFalse(routing["keyword_hits"]["escalation"])

    def test_rescore_wait_and_history(self):
        body = dict(emotion_model="zh_svm", emotion="angry", confidence=.9, transcript="退款")
        for wait, expected in [(0, "attention_queue"), (150, "priority_queue")]:
            r = self.client.post("/api/route", json={**body, "wait_seconds": wait})
            self.assertEqual(r.json()["routing"]["route"], expected)
        frames = [prediction(a)["emotion_prediction"]["probabilities"] for a in (.1, .7, .8)]
        r = self.client.post("/api/route", json={**body, "history": frames}).json()
        self.assertEqual(r["trend"]["state"], "worsening")
        self.assertEqual(r["routing"]["route"], "priority_queue")
        for extra in [{"wait_seconds": -1}, {"history": [{**frames[0], "sad": .9}]},
                      {"history": frames * 2}, {"confidence": 1.2}]:
            self.assertEqual(self.client.post("/api/route", json={**body, **extra}).status_code, 422)

    def test_upload_session(self):
        key = self.client.post("/api/calls?model=zh_svm").json()["call_id"]
        path = "/api/calls/" + key

        def submit(number, **extra):
            form = dict(emotion_model="zh_svm", call_id=key, segment_id=number)
            return self.client.post("/api/analyze", data={**form, **extra}, files={"audio": ("x.wav", b"x")})

        with patch.object(api, "analyze_recording", return_value=prediction(.4)):
            self.assertEqual(submit(1, emotion_model="unknown").status_code, 409)
            self.assertEqual(submit(1, end_sec=10).status_code, 200)
            self.assertEqual(submit(1).status_code, 409)
            self.assertEqual(submit(2, end_sec=11).status_code, 409)
            response = submit(2, end_sec=18, wait_seconds=150)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["routing"]["contributions"]["waiting"], .05)
            ended = self.client.post(path + "/end").json()
            self.assertEqual(ended["status"], "ended")
            self.assertEqual(ended["segments"][1]["start_sec"], 14)
            self.assertEqual(submit(3).status_code, 409)
            self.assertEqual(self.client.get(path).json(), ended)
            self.assertEqual(self.client.get("/api/calls/unknown").status_code, 404)

    def test_stream_protocol(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(128000))
        data = buffer.getvalue()
        headers = {"origin": "http://localhost:5173"}
        with patch.object(api, "segment", side_effect=[prediction(a) for a in (.1, .7, .8)]) as segment:
            with self.client.websocket_connect("/api/stream?model=zh_svm&asr=false", headers=headers) as ws:
                ws.send_bytes(data)
                first = ws.receive_json()
                self.assertEqual(first["transcript"], "您好")
                self.assertEqual(first["segment_id"], 1)
                segment.assert_called_once_with(data, "zh_svm", False)
                for number in [2, 3]:
                    ws.send_bytes(data)
                    current = ws.receive_json()
                    self.assertEqual(current["call_id"], first["call_id"])
                    self.assertEqual(current["segment_id"], number)
                self.assertEqual(current["trend"]["state"], "worsening")
                self.assertGreater(current["routing"]["contributions"]["trend"], 0)
                ws.send_bytes(data[:-10])
                with self.assertRaises(WebSocketDisconnect) as closed:
                    ws.receive_json()
                self.assertEqual(closed.exception.code, 1003)

        saved = self.client.get("/api/calls/" + first["call_id"]).json()
        self.assertEqual(saved["status"], "ended")
        self.assertEqual(len(saved["segments"]), 3)
        self.assertEqual(saved["segments"][-1]["routing"], current["routing"])

    def test_stream_rejects_foreign_site(self):
        with self.assertRaises(WebSocketDisconnect) as closed:
            with self.client.websocket_connect("/api/stream", headers={"origin": "https://example.org"}):
                self.fail("unrelated origin was accepted")
        self.assertEqual(closed.exception.code, 1008)


if __name__ == "__main__":
    unittest.main()
