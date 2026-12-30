"""Rebuild offline demo snapshots with python -m frontend.generate_cases."""
import argparse
import json
import tempfile
from pathlib import Path

import soundfile as sf

from backend.api import MODEL_THRESHOLDS, analyze_recording, RoutingRequest, rescore
from backend.algorithms.emotion_trend import WINDOW

base = Path(__file__).parent
cases = [
    ("退款进度投诉", "您好，我上周申请的退款，怎么还没有到账？我已经等了很久了，打了好几次电话，一直都没人处理。麻烦帮我转接主管，我要投诉。"),
    ("账户安全求助", "你好，我的手机刚刚收到一条扣款短信。这笔钱不是我花的，我怀疑我的账户被盗了。请赶快冻结我的账户。"),
    ("套餐续费咨询", "您好，我想查询一下这个月的话费。还有，我的流量套餐下个月会自动续费吗？"),
]


def update_routing(result, points):
    prediction = result["emotion_prediction"]
    response = rescore(RoutingRequest(
        emotion_model=result["emotion_model"], emotion=prediction["emotion"],
        confidence=prediction["confidence"], transcript=result["transcript"],
        history=[p["values"] for p in points[-WINDOW:]],
    ))
    result["routing"] = response["routing"]


def build(index, title, text, model):
    path = base / "public" / "cases" / f"{index}.wav"
    limits = MODEL_THRESHOLDS[model]

    def analyze(file, transcript):
        return analyze_recording(file, transcript, model, limits["medium"], limits["high"])

    result = analyze(path, text)
    result["emotion_prediction"].pop("audio_path", None)
    samples, rate = sf.read(path)
    points = []
    with tempfile.TemporaryDirectory() as temp:
        part = Path(temp) / "clip.wav"
        for offset in range(0, len(samples), 2 * rate):
            start = min(offset, len(samples) - 2 * rate)
            sf.write(part, samples[start:start + 2 * rate], rate)
            values = analyze(part, "")["emotion_prediction"]
            points.append({"time": round((start + 2 * rate) / rate, 1), "values": values["probabilities"]})
    update_routing(result, points)
    print(title, model, result["emotion_prediction"], result["routing"]["route_zh"], flush=True)
    return dict(title=title, result=result, points=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_THRESHOLDS, help="Only refresh this model's cases")
    selection = parser.parse_args().model
    for name in ([selection] if selection else MODEL_THRESHOLDS):
        data = [build(i, title, text, name) for i, (title, text) in enumerate(cases)]
        (base / "src" / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
