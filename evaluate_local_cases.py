"""Evaluate local recordings and publish selected cases using filename labels."""
import os
import json
import subprocess
from pathlib import Path

from predict_emotion_cnn import predict_emotion_cnn
from predict_emotion_zh import predict_emotion_zh

os.environ["FUNASR_MODELSCOPE_LOCAL_ONLY"] = "1"
root = Path(__file__).resolve().parent
out = root / "results/local_cases"
out.mkdir(parents=True, exist_ok=True)
sources = sorted((root.parent / "情绪语音").glob("*.m4a"))
labels = dict(中性="neutral", 悲伤="sad", 愤怒="angry", 紧张="fearful")
records = []
for i, src in enumerate(sources):
    path = out / f"{i}.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(path)], check=True)
    cnn = predict_emotion_cnn(path, root / "models/cnn_zh_v2_inverse/cnn_logmel_zh.pt", .4, .7)
    svm = predict_emotion_zh(path)
    for pred in (cnn, svm):
        pred.pop("audio_path")
    records.append(dict(id=i, source=src.name, reference=labels[src.name[:2]], zh_svm=svm, zh_cnn=cnn))
    print(i, src.stem, svm["emotion"], svm["confidence"], cnn["emotion"], cnn["confidence"], flush=True)
(out / "scores.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")
