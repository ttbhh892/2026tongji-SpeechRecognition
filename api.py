"""FastAPI backend for the EmoRoute real frontend."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import tempfile
import wave
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from backend.services import asr_service
from backend.database.database import Database
from emotion_trend import WINDOW, analyze_trend, emotion_risk
from backend.services.queue_manager import QueueConflict, QueueManager
from backend.services.session_manager import CallConflict, SessionManager
from route_call import MODEL_THRESHOLDS
from routing_engine import route_call


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATHS = {
    "zh_svm": SCRIPT_DIR / "models" / "emotion2vec_svm_zh.joblib",
    "svm": SCRIPT_DIR / "models" / "svm_egemaps.joblib",
    "cnn": SCRIPT_DIR / "models" / "cnn_logmel.pt",
}
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
sessions = SessionManager()
queue_manager = QueueManager()
queue_watchers: set[asyncio.Event] = set()
database: Database | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global database, sessions, queue_manager
    previous = database, sessions, queue_manager
    store = Database(os.environ.get("EMOROUTE_DB", SCRIPT_DIR / "data" / "emoroute.sqlite3"))
    database, sessions, queue_manager = store, SessionManager(db=store), QueueManager(db=store)
    try:
        yield
    finally:
        database, sessions, queue_manager = previous


app = FastAPI(
    lifespan=lifespan,
    title="EmoRoute API",
    version="1.0.0",
    description="Speech-emotion recognition and confidence-gated customer-service routing.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def analyze_recording(
    audio_path: Path,
    transcript: str,
    emotion_model: str,
    medium_threshold: float,
    high_threshold: float,
) -> dict:
    model_path = MODEL_PATHS[emotion_model]
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if emotion_model == "zh_svm":
        from predict_emotion_zh import predict_emotion_zh

        prediction = predict_emotion_zh(
            audio_path,
            model_path=model_path,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
            device_name="auto",
        )
    elif emotion_model == "svm":
        from predict_emotion import predict_emotion

        prediction = predict_emotion(
            audio_path,
            model_path=model_path,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
        )
    else:
        from predict_emotion_cnn import predict_emotion_cnn

        prediction = predict_emotion_cnn(
            audio_path,
            model_path=model_path,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
            device_name="auto",
        )

    routing = route_call(
        prediction,
        transcript=transcript,
        medium_threshold=medium_threshold,
        high_threshold=high_threshold,
    )
    return {
        "emotion_model": emotion_model,
        "emotion_prediction": prediction,
        "transcript": transcript,
        "routing": routing,
    }


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "default_model": "zh_svm",
        "models": {name: path.is_file() for name, path in MODEL_PATHS.items()},
        "model_thresholds": MODEL_THRESHOLDS,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "accepted_audio": sorted(ALLOWED_SUFFIXES),
    }


@app.get("/api/features")
def features() -> dict:
    return {"asr": asr_service.available(), "stream": True}


@asynccontextmanager
async def uploaded_audio(audio: UploadFile):
    suffix = Path(audio.filename or "audio.wav").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type. Accepted: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            temporary_path = Path(handle.name)
            total_bytes = 0
            while chunk := await audio.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Audio file exceeds 25 MB")
                handle.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty")

        yield temporary_path
    except FileNotFoundError as exc:
        raise HTTPException(503, "模型文件不可用") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, "分析失败，请检查音频和模型") from exc
    finally:
        await audio.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


async def recognize(path: Path) -> str:
    if not asr_service.available():
        raise HTTPException(503, "未安装 Whisper 或未配置本地权重")
    return await run_in_threadpool(asr_service.transcribe, path)


@app.post("/api/transcribe")
async def transcribe_upload(audio: UploadFile) -> dict:
    async with uploaded_audio(audio) as path:
        return {"transcript": await recognize(path)}


def session_operation(operation, *args):
    try:
        return operation(*args)
    except KeyError as exc:
        raise HTTPException(404, "通话不存在或已过期") from exc
    except CallConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/history")
def call_history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=10**9),
                 q: str = Query("", max_length=128)):
    return database.history(limit, offset, q.strip())


@app.get("/api/history/{call_id}")
def history_detail(call_id: str):
    return session_operation(database.detail, call_id)


@app.post("/api/calls", status_code=201)
async def start_call(model: str = "svm"):
    if model not in MODEL_PATHS:
        raise HTTPException(400, "未知情绪模型")
    key = session_operation(sessions.start, model, "upload")
    return sessions.snapshot(key)


@app.get("/api/calls/{call_id}")
async def get_call(call_id: str):
    return session_operation(sessions.snapshot, call_id)


@app.post("/api/calls/{call_id}/end")
async def end_call(call_id: str):
    return session_operation(sessions.snapshot, call_id, True)


Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ProbabilityFrame(BaseModel):
    neutral: Probability
    sad: Probability
    angry: Probability
    fearful: Probability

    @model_validator(mode="after")
    def normalized(self):
        if abs(sum(self.model_dump().values()) - 1) > 0.0001:
            raise ValueError("情绪概率之和应为 1")
        return self


class CallEvidence(BaseModel):
    emotion_model: Literal["svm", "cnn", "zh_svm"]
    emotion: Literal["neutral", "sad", "angry", "fearful"]
    confidence: Probability
    transcript: str = ""


class RoutingRequest(CallEvidence):
    history: list[ProbabilityFrame] = Field(default_factory=list, max_length=WINDOW)
    wait_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)


@app.post("/api/route")
def rescore(body: RoutingRequest):
    """Recompute a simulation decision without rerunning ASR or emotion models."""
    limits = MODEL_THRESHOLDS[body.emotion_model]
    trend = analyze_trend([emotion_risk(frame.model_dump()) for frame in body.history])
    routing = route_call(
        {"emotion": body.emotion, "confidence": body.confidence}, body.transcript,
        limits["medium"], limits["high"], trend=trend, wait_seconds=body.wait_seconds,
    )
    return {"routing": routing, "trend": trend}


class QueuePoint(BaseModel):
    time: float = Field(gt=0, allow_inf_nan=False)
    values: ProbabilityFrame


class QueueInput(CallEvidence):
    call_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    source: str = Field(default="客服通话", max_length=320)
    transcript: str = Field(default="", max_length=20000)
    points: list[QueuePoint] = Field(default_factory=list, max_length=300)

    @model_validator(mode="after")
    def chronological(self):
        if any(b.time <= a.time for a, b in zip(self.points, self.points[1:])):
            raise ValueError("趋势时间必须递增")
        return self


class Agent(BaseModel):
    agent: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


def queue_change(operation, *args, **kwargs):
    try:
        result = operation(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, "队列中不存在该通话") from exc
    except QueueConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    for event in queue_watchers:
        event.set()
    return result


@app.get("/api/queue")
async def get_queue():
    return queue_manager.snapshot()


@app.post("/api/queue/join")
async def join_queue(body: QueueInput):
    return queue_change(queue_manager.join, body.model_dump())


@app.put("/api/queue/{ticket_id}")
async def update_queue(ticket_id: str, body: QueueInput):
    return queue_change(queue_manager.join, body.model_dump(), update_id=ticket_id)


@app.post("/api/queue/{ticket_id}/accept")
async def accept_call(ticket_id: str, body: Agent):
    return queue_change(queue_manager.accept, ticket_id, body.agent)


@app.post("/api/queue/{ticket_id}/finish")
async def finish_call(ticket_id: str, body: Agent):
    return queue_change(queue_manager.remove, ticket_id, body.agent)


@app.delete("/api/queue/{ticket_id}")
async def cancel_call(ticket_id: str):
    return queue_change(queue_manager.remove, ticket_id)


@app.websocket("/api/queue/stream")
async def queue_stream(ws: WebSocket):
    origin = urlsplit(ws.headers.get("origin", ""))
    if origin.hostname not in ("127.0.0.1", "localhost", "::1", ws.url.hostname):
        return await ws.close(code=1008)
    await ws.accept()
    changed = asyncio.Event()
    queue_watchers.add(changed)
    disconnected = asyncio.create_task(ws.receive())
    try:
        while True:
            changed.clear()
            await ws.send_json(queue_manager.snapshot())
            # Coalesce updates for slow clients and refresh elapsed waits even
            # when nobody interacts with the queue.
            update = asyncio.create_task(changed.wait())
            try:
                await asyncio.wait([disconnected, update], timeout=15,
                                   return_when=asyncio.FIRST_COMPLETED)
                if disconnected.done():
                    if disconnected.result()["type"] != "websocket.disconnect":
                        await ws.close(code=1003)
                    return
            finally:
                update.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        disconnected.cancel()
        queue_watchers.discard(changed)


@app.post("/api/analyze")
async def analyze(
    audio: Annotated[UploadFile, File(description="Customer-service audio recording")],
    transcript: Annotated[str, Form()] = "",
    asr: Annotated[bool, Form()] = False,
    emotion_model: Annotated[str, Form()] = "zh_svm",
    medium_threshold: Annotated[float | None, Form()] = None,
    high_threshold: Annotated[float | None, Form()] = None,
    call_id: Annotated[str | None, Form()] = None,
    summary_id: Annotated[str | None, Form()] = None,
    segment_id: Annotated[int | None, Form(ge=1)] = None,
    end_sec: Annotated[float | None, Form(gt=0, allow_inf_nan=False)] = None,
    wait_seconds: Annotated[float, Form(ge=0, allow_inf_nan=False)] = 0,
) -> dict:
    if summary_id and call_id:
        raise HTTPException(422, "整段复核和分段提交不能同时进行")
    if (call_id is None) != (segment_id is None) or (end_sec is not None and not call_id):
        raise HTTPException(422, "请同时提供 call_id 和 segment_id")
    if call_id is not None:
        session_operation(sessions.validate, call_id, emotion_model, "upload", segment_id)
    if emotion_model not in MODEL_PATHS:
        raise HTTPException(status_code=400, detail="emotion_model must be 'zh_svm', 'svm', or 'cnn'")
    defaults = MODEL_THRESHOLDS[emotion_model]
    medium = defaults["medium"] if medium_threshold is None else medium_threshold
    high = defaults["high"] if high_threshold is None else high_threshold
    if not 0.0 < medium < high < 1.0:
        raise HTTPException(status_code=422, detail="Thresholds must satisfy 0 < medium < high < 1")

    async with uploaded_audio(audio) as path:
        text = transcript.strip()
        if asr and not text:
            text = await recognize(path)
        result = await run_in_threadpool(analyze_recording, path, text, emotion_model, medium, high)
        if call_id is None:
            trend = None
            if summary_id and database:
                saved = session_operation(database.detail, summary_id)
                if saved["segments"] and saved["model"] == emotion_model:
                    trend = saved["segments"][-1]["trend"]
            if wait_seconds or trend:
                result["routing"] = route_call(result["emotion_prediction"], text, medium, high,
                                               wait_seconds=wait_seconds, trend=trend)
            if database:
                result["call_id"] = session_operation(database.summary, summary_id, result)
            return result
        return session_operation(sessions.append, call_id, emotion_model, "upload", segment_id,
                                 result, end_sec, wait_seconds)


def valid_segment(data: bytes) -> bool:
    """Accept 0.2–10 seconds of mono 16 kHz, 16-bit PCM."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            frames = wav.getnframes()
            return (
                wav.getnchannels() == 1 and wav.getsampwidth() == 2
                and wav.getframerate() == 16000 and 3200 <= frames <= 160000
                and len(wav.readframes(frames)) == frames * 2
            )
    except (wave.Error, EOFError, ValueError):
        return False


def segment(content: bytes, model: str, use_asr: bool) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.wav"
        path.write_bytes(content)
        text = asr_service.transcribe(path) if use_asr else ""
        limits = MODEL_THRESHOLDS[model]
        return analyze_recording(path, text, model, limits["medium"], limits["high"])


@app.websocket("/api/stream")
async def stream(ws: WebSocket, model: str = "svm", asr: bool = True):
    origin = urlsplit(ws.headers.get("origin", ""))
    if origin.hostname not in ("127.0.0.1", "localhost", "::1", ws.url.hostname) or model not in MODEL_PATHS:
        return await ws.close(code=1008)
    await ws.accept()
    try:
        key = sessions.start(model, "stream")
    except CallConflict:
        return await ws.close(code=1013, reason="too many calls")
    number = 0
    use_asr = asr and asr_service.available()
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None or len(data) > 320_044 or not valid_segment(data):
                return await ws.close(code=1003, reason="expected 16 kHz mono PCM16 WAV")
            result = await run_in_threadpool(segment, data, model, use_asr)
            number += 1
            await ws.send_json(sessions.append(key, model, "stream", number, result))
    except WebSocketDisconnect:
        return
    except (KeyError, CallConflict):
        await ws.close(code=1008, reason="call expired or ended")
    except (Exception, SystemExit):
        logging.getLogger(__name__).exception("Segment analysis failed")
        await ws.close(code=1011, reason="segment analysis failed")
    finally:
        with suppress(KeyError):
            sessions.snapshot(key, finish=True)
