"""Replay three local synthetic calls through Whisper, Chinese SVM. No network needed."""
import csv
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, butter, sosfilt

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.services import asr_service
from frontend.generate_cases import cases, update_routing
from backend.api import analyze_recording, MODEL_THRESHOLDS
from backend.algorithms.predict_emotion import load_audio

ROOT = Path(__file__).resolve().parents[2]
RATE = 16000


def mix(signal, noise, snr=10):
    gain = np.linalg.norm(signal) / (np.linalg.norm(noise) * 10 ** (snr / 20))
    y = signal + gain * noise
    return y / max(1, np.max(np.abs(y)))


def variants(signal, other, seed):
    rng = np.random.default_rng(seed)
    yield "clean", signal
    yield "speech", mix(signal, np.resize(other, len(signal)))
    clicks = np.zeros(len(signal))
    for start in range(0, len(signal) - 800, 4000):
        i = start + int(rng.integers(0, 400))
        clicks[i:i+400] = rng.normal(size=400) * np.exp(-np.arange(400)/70)
    yield "clicks", mix(signal, clicks)
    # Approximate a narrowband telephone channel with 8-bit mu-law quantization.
    filtered = sosfilt(butter(4, [300, 3400], fs=RATE, btype="bandpass", output="sos"), signal)
    x = np.clip(resample_poly(filtered, 1, 2), -1, 1)
    encoded = np.sign(x) * np.log1p(255 * abs(x)) / np.log(256)
    q = np.round((encoded + 1) * 127.5) / 127.5 - 1
    yield "phone", resample_poly(np.sign(q) * np.expm1(abs(q)*np.log(256))/255, 2, 1)[:len(signal)]


def main():
    torch.set_num_threads(4)
    signals = [load_audio(ROOT / "frontend/public/cases" / f"{i}.wav") for i in range(len(cases))]
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.wav"
        for i, (title, _) in enumerate(cases):
            for condition, data in variants(signals[i], signals[(i+1) % len(signals)], 2026+i):
                sf.write(path, data, RATE)
                text = asr_service.transcribe(path)
                print(title, condition, text, flush=True)
                for model in ("zh_svm",):
                    limits = MODEL_THRESHOLDS[model]

                    def predict(transcript):
                        return analyze_recording(path, transcript, model, limits["medium"], limits["high"])

                    sf.write(path, data, RATE)
                    result = predict(text)
                    points = []
                    for j in range(0, len(data), 4*RATE):
                        chunk = data[j:j+4*RATE]
                        if len(chunk) >= RATE//5:
                            sf.write(path, chunk, RATE)
                            points.append({"values": predict("")["emotion_prediction"]["probabilities"]})
                    update_routing(result, points)
                    pred = result["emotion_prediction"]
                    rows.append(dict(case=title, condition=condition, model=model,
                                     asr=asr_service.checkpoint.name, transcript=text,
                                     emotion=pred["emotion"], confidence=pred["confidence"],
                                     route=result["routing"]["route_zh"], score=result["routing"]["routing_score"]))
    output = ROOT / "results/routing/noise.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
