"""Optional local streaming adapter. Run from repository root with uvicorn frontend.server:app."""
import asyncio
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api import ALLOWED_SUFFIXES, MAX_UPLOAD_BYTES, MODEL_THRESHOLDS, analyze_recording, app
from predict_emotion import load_audio

cache = Path.home() / ".cache/whisper"
default_model = cache / ("small.pt" if (cache / "small.pt").is_file() else "base.pt")
checkpoint = Path(os.environ.get("EMOROUTE_WHISPER", default_model))
inference_lock = asyncio.Lock()


@lru_cache(maxsize=1)
def recognizer():
    import whisper
    return whisper.load_model(str(checkpoint))


def transcribe(path):
    import numpy as np
    samples = load_audio(path)
    if np.max(np.abs(samples)) < 0.003:
        return ""
    model = recognizer()
    result = model.transcribe(samples, language="zh", fp16=model.device.type == "cuda",
                              initial_prompt="您好，客服。请问有什么可以帮您？", temperature=0)
    return result["text"].strip()


@app.get("/api/features")
def features():
    from importlib.util import find_spec
    return {"asr": checkpoint.is_file() and find_spec("whisper") is not None, "stream": True}


@app.post("/api/transcribe")
async def transcribe_upload(audio: UploadFile):
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "不支持的音频格式")
    if not features()["asr"]:
        raise HTTPException(503, "未安装 Whisper 或未配置本地权重")
    content = await audio.read(MAX_UPLOAD_BYTES + 1)
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "文件为空或超过 25 MB")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("upload" + suffix)
        path.write_bytes(content)
        async with inference_lock:
            try:
                return {"transcript": await run_in_threadpool(transcribe, path)}
            except (ValueError, RuntimeError, OSError) as error:
                raise HTTPException(400, "转写失败，请检查音频和模型") from error


def segment(content, model, use_asr):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.wav"
        path.write_bytes(content)
        text = transcribe(path) if use_asr else ""
        limits = MODEL_THRESHOLDS[model]
        return analyze_recording(path, text, model, limits["medium"], limits["high"])


@app.websocket("/api/stream")
async def stream(ws: WebSocket, model: str = "svm", asr: bool = True):
    origin = urlsplit(ws.headers.get("origin", ""))
    if origin.hostname not in ("127.0.0.1", "localhost", "::1", ws.url.hostname) or model not in MODEL_THRESHOLDS:
        return await ws.close(code=1008)
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            if len(data) > 320_044 or data[:4] != b"RIFF":
                return await ws.close(code=1003)
            async with inference_lock:
                result = await run_in_threadpool(segment, data, model, asr and features()["asr"])
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    except (Exception, SystemExit):
        await ws.close(code=1011, reason="segment analysis failed")


dist = Path(__file__).with_name("dist")
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
