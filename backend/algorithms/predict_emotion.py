"""Predict emotion probabilities for one audio file using the SVM baseline."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16_000
EMOTION_ZH = {
    "neutral": "中性",
    "angry": "愤怒",
    "sad": "悲伤",
    "fearful": "恐惧或紧张",
}


def import_dependencies():
    try:
        import joblib
        import opensmile
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install "
            "opensmile scikit-learn joblib"
        ) from exc
    return joblib, opensmile


def load_audio(path: Path) -> np.ndarray:
    signal, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if signal.shape[0] == 0:
        raise ValueError(f"Empty audio file: {path}")
    mono = signal.mean(axis=1, dtype=np.float32)
    if sample_rate != TARGET_SR:
        divisor = math.gcd(int(sample_rate), TARGET_SR)
        mono = resample_poly(
            mono,
            TARGET_SR // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    if len(mono) < int(TARGET_SR * 0.20):
        raise ValueError("Audio is too short; provide at least 0.20 seconds")
    return np.clip(mono, -1.0, 1.0)


def make_smile(opensmile):
    smile_type = opensmile.Smile
    if not opensmile.__file__.isascii():
        # openSMILE encodes config filenames as ASCII. A project-local venv
        # can share the non-ASCII parent directory with the working directory.
        class RelativeSmile(opensmile.Smile):
            @property
            def default_config_root(self):
                return os.path.relpath(super().default_config_root)

        smile_type = RelativeSmile
    return smile_type(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def confidence_level(confidence: float, medium_threshold: float, high_threshold: float) -> str:
    if confidence >= high_threshold:
        return "high"
    if confidence >= medium_threshold:
        return "medium"
    return "low"


def predict_emotion(
    audio_path: str | Path,
    model_path: str | Path | None = None,
    medium_threshold: float = 0.40,
    high_threshold: float = 0.50,
) -> dict[str, Any]:
    """Return emotion, probabilities, and confidence for one audio file."""
    if not 0.0 < medium_threshold < high_threshold < 1.0:
        raise ValueError("Thresholds must satisfy 0 < medium < high < 1")

    script_dir = Path(__file__).resolve().parents[2]
    audio_path = Path(audio_path).resolve()
    model_path = Path(model_path or (script_dir / "models" / "svm_egemaps.joblib")).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    joblib, opensmile = import_dependencies()
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "label_names" not in bundle:
        raise ValueError("Unexpected model bundle format")

    signal = load_audio(audio_path)
    frame = make_smile(opensmile).process_signal(signal, TARGET_SR)
    if len(frame) != 1:
        raise ValueError(f"Expected one feature row, received {len(frame)}")
    feature_names = [str(column) for column in frame.columns]
    expected_names = [str(name) for name in bundle.get("feature_names", [])]
    if expected_names and feature_names != expected_names:
        raise ValueError("Extracted feature names do not match the trained model")

    features = frame.to_numpy(dtype=np.float32, copy=True)
    model = bundle["model"]
    predicted_id = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    classes = [int(value) for value in model.classes_]
    probability_by_id = {class_id: float(probabilities[i]) for i, class_id in enumerate(classes)}
    label_names = [str(name) for name in bundle["label_names"]]
    predicted_label = label_names[predicted_id]
    confidence = probability_by_id[predicted_id]

    result = {
        "audio_path": audio_path.as_posix(),
        "duration_sec": round(len(signal) / TARGET_SR, 4),
        "emotion": predicted_label,
        "emotion_zh": EMOTION_ZH.get(predicted_label, predicted_label),
        "confidence": round(confidence, 6),
        "confidence_level": confidence_level(confidence, medium_threshold, high_threshold),
        "needs_manual_review": confidence < medium_threshold,
        "probabilities": {
            label: round(probability_by_id.get(index, 0.0), 6)
            for index, label in enumerate(label_names)
        },
    }
    return result


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio file to classify")
    parser.add_argument(
        "--model",
        type=Path,
        default=script_dir / "models" / "svm_egemaps.joblib",
    )
    parser.add_argument("--medium-threshold", type=float, default=0.40)
    parser.add_argument("--high-threshold", type=float, default=0.50)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_emotion(
        args.audio,
        args.model,
        medium_threshold=args.medium_threshold,
        high_threshold=args.high_threshold,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
