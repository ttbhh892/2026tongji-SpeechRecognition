"""Predict emotion probabilities for one recording with the trained CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cnn_calibration import calibrate_probabilities

from emotion_cnn import (
    EMOTION_ZH,
    LABEL_NAMES,
    TARGET_SR,
    LogMelExtractor,
    TemporalEmotionCNN,
    load_audio,
    load_checkpoint,
    split_audio_chunks,
)


def confidence_level(confidence: float, medium_threshold: float, high_threshold: float) -> str:
    if confidence >= high_threshold:
        return "high"
    if confidence >= medium_threshold:
        return "medium"
    return "low"


def predict_emotion_cnn(
    audio_path: str | Path,
    model_path: str | Path | None = None,
    medium_threshold: float = 0.50,
    high_threshold: float = 0.80,
    device_name: str = "auto",
) -> dict[str, Any]:
    if not 0.0 < medium_threshold < high_threshold < 1.0:
        raise ValueError("Thresholds must satisfy 0 < medium < high < 1")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu, or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    script_dir = Path(__file__).resolve().parent
    audio_path = Path(audio_path).resolve()
    model_path = Path(model_path or (script_dir / "models" / "cnn_logmel.pt")).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    selected_device = "cuda" if device_name == "auto" and torch.cuda.is_available() else device_name
    if selected_device == "auto":
        selected_device = "cpu"
    device = torch.device(selected_device)
    checkpoint = load_checkpoint(model_path, device)
    label_names = [str(name) for name in checkpoint.get("label_names", LABEL_NAMES)]
    n_mels = int(checkpoint["n_mels"])
    seconds = float(checkpoint["seconds"])
    dropout = float(checkpoint.get("dropout", 0.25))

    model = TemporalEmotionCNN(n_mels=n_mels, num_classes=len(label_names), dropout=dropout).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    extractor = LogMelExtractor(n_mels=n_mels).to(device)

    signal = load_audio(audio_path)
    if len(signal) < int(TARGET_SR * 0.20):
        raise ValueError("Audio is too short; provide at least 0.20 seconds")
    chunks = split_audio_chunks(signal, int(round(seconds * TARGET_SR)), overlap=0.5)
    waveforms = torch.from_numpy(np.stack(chunks)).to(device)
    with torch.inference_mode():
        features = extractor(waveforms)
        probabilities = torch.cat([
            torch.softmax(model(part), dim=1) for part in features.split(64)
        ]).mean(dim=0).cpu().numpy()

    probabilities = calibrate_probabilities(probabilities, checkpoint.get('calibration'))
    predicted_id = int(np.argmax(probabilities))
    predicted_label = label_names[predicted_id]
    confidence = float(probabilities[predicted_id])
    return {
        "model": checkpoint.get("model_id", "cnn_logmel"),
        "audio_path": audio_path.as_posix(),
        "duration_sec": round(len(signal) / TARGET_SR, 4),
        "num_chunks": len(chunks),
        "calibrated": bool(checkpoint.get('calibration')),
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
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio file to classify")
    parser.add_argument("--model", type=Path, default=script_dir / "models" / "cnn_logmel.pt")
    parser.add_argument("--medium-threshold", type=float, default=0.50)
    parser.add_argument("--high-threshold", type=float, default=0.80)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_emotion_cnn(
        args.audio,
        args.model,
        medium_threshold=args.medium_threshold,
        high_threshold=args.high_threshold,
        device_name=args.device,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
