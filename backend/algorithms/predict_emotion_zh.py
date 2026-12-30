"""Predict four Chinese speech-emotion classes with emotion2vec + SVM."""

from __future__ import annotations

import argparse
import os
import json
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf

from backend.algorithms.predict_emotion import EMOTION_ZH, TARGET_SR, confidence_level, load_audio


_MODEL_LOCK = threading.Lock()


def import_dependencies():
    try:
        import torch
        from funasr import AutoModel
    except ImportError as exc:
        raise SystemExit(
            "Missing emotion2vec dependencies. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install -r requirements/requirements-emotiontalk.txt"
        ) from exc
    return torch, AutoModel


@lru_cache(maxsize=4)
def load_classifier(model_path: str) -> dict[str, Any]:
    bundle = joblib.load(model_path)
    required = {"model", "label_names", "embedding_model", "temperature"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"Unexpected Chinese model bundle: {model_path}")
    return bundle


@lru_cache(maxsize=2)
def load_embedding_model(model_id: str, hub: str, device: str):
    _, AutoModel = import_dependencies()
    if model_id == "iic/emotion2vec_plus_base" and hub in ("ms", "modelscope"):
        local = Path.home() / ".cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master"
        if os.getenv("FUNASR_MODELSCOPE_LOCAL_ONLY") == "1" and (local / "model.pt").is_file():
            model_id = str(local)
    return AutoModel(
        model=model_id,
        hub=hub,
        device=device,
        disable_update=True,
    )


def softmax_probabilities(scores: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(scores, dtype=np.float64) / temperature
    scaled -= np.max(scaled)
    exponent = np.exp(scaled)
    return exponent / exponent.sum()


def extract_embedding(signal: np.ndarray, embedding_model: Any) -> np.ndarray:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temporary_path = Path(handle.name)
        sf.write(temporary_path, signal, TARGET_SR, subtype="PCM_16")
        # FunASR's progress and model internals are not guaranteed thread-safe.
        with _MODEL_LOCK:
            result = embedding_model.generate(
                input=str(temporary_path),
                granularity="utterance",
                extract_embedding=True,
            )
        if not isinstance(result, list) or not result or "feats" not in result[0]:
            raise ValueError("Unexpected emotion2vec inference result")
        embedding = np.asarray(result[0]["feats"], dtype=np.float32).squeeze()
        if embedding.ndim != 1 or not np.isfinite(embedding).all():
            raise ValueError(f"Invalid emotion2vec embedding: {embedding.shape}")
        return embedding
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def predict_emotion_zh(
    audio_path: str | Path,
    model_path: str | Path | None = None,
    medium_threshold: float = 0.40,
    high_threshold: float = 0.65,
    device_name: str = "auto",
    hub: str = "ms",
) -> dict[str, Any]:
    if not 0.0 < medium_threshold < high_threshold < 1.0:
        raise ValueError("Thresholds must satisfy 0 < medium < high < 1")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu, or cuda")
    script_dir = Path(__file__).resolve().parents[2]
    audio_path = Path(audio_path).resolve()
    model_path = Path(model_path or (script_dir / "models" / "emotion2vec_svm_zh.joblib")).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    torch, _ = import_dependencies()
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    selected_device = "cuda:0" if device_name == "auto" and torch.cuda.is_available() else device_name
    if selected_device == "auto":
        selected_device = "cpu"

    bundle = load_classifier(str(model_path))
    signal = load_audio(audio_path)
    emotion2vec = load_embedding_model(
        str(bundle["embedding_model"]),
        hub,
        selected_device,
    )
    embedding = extract_embedding(signal, emotion2vec)
    expected_dimension = int(bundle.get("embedding_dimension", embedding.size))
    if embedding.size != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {embedding.size}"
        )

    features = embedding.reshape(1, -1)
    classifier = bundle["model"]
    predicted_id = int(classifier.predict(features)[0])
    scores = np.asarray(classifier.decision_function(features)[0], dtype=np.float64)
    probabilities = softmax_probabilities(scores, float(bundle["temperature"]))
    label_names = [str(name) for name in bundle["label_names"]]
    predicted_label = label_names[predicted_id]
    confidence = float(probabilities[predicted_id])
    return {
        "model": "emotion2vec_svm_zh",
        "audio_path": audio_path.as_posix(),
        "duration_sec": round(len(signal) / TARGET_SR, 4),
        "emotion": predicted_label,
        "emotion_zh": EMOTION_ZH.get(predicted_label, predicted_label),
        "confidence": round(confidence, 6),
        "confidence_level": confidence_level(confidence, medium_threshold, high_threshold),
        "needs_manual_review": confidence < medium_threshold,
        "probabilities": {
            label: round(float(probabilities[index]), 6)
            for index, label in enumerate(label_names)
        },
    }


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=script_dir / "models" / "emotion2vec_svm_zh.joblib",
    )
    parser.add_argument("--medium-threshold", type=float, default=0.40)
    parser.add_argument("--high-threshold", type=float, default=0.65)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--hub", choices=["ms", "modelscope", "hf", "huggingface"], default="ms")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_emotion_zh(
        args.audio,
        model_path=args.model,
        medium_threshold=args.medium_threshold,
        high_threshold=args.high_threshold,
        device_name=args.device,
        hub=args.hub,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
