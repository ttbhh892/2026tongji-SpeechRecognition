"""FastAPI backend for the EmoRoute real frontend."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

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


app = FastAPI(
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


@app.post("/api/analyze")
async def analyze(
    audio: Annotated[UploadFile, File(description="Customer-service audio recording")],
    transcript: Annotated[str, Form()] = "",
    emotion_model: Annotated[str, Form()] = "zh_svm",
    medium_threshold: Annotated[float | None, Form()] = None,
    high_threshold: Annotated[float | None, Form()] = None,
) -> dict:
    if emotion_model not in MODEL_PATHS:
        raise HTTPException(status_code=400, detail="emotion_model must be 'zh_svm', 'svm', or 'cnn'")
    suffix = Path(audio.filename or "audio.wav").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type. Accepted: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    defaults = MODEL_THRESHOLDS[emotion_model]
    medium = defaults["medium"] if medium_threshold is None else medium_threshold
    high = defaults["high"] if high_threshold is None else high_threshold
    if not 0.0 < medium < high < 1.0:
        raise HTTPException(status_code=422, detail="Thresholds must satisfy 0 < medium < high < 1")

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

        return await run_in_threadpool(
            analyze_recording,
            temporary_path,
            transcript.strip(),
            emotion_model,
            medium,
            high,
        )
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await audio.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
