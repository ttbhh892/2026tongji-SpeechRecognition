"""Run emotion recognition and routing for one customer-service recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routing_engine import route_call


MODEL_THRESHOLDS = {
    "zh_svm": {"medium": 0.40, "high": 0.65},
    "svm": {"medium": 0.40, "high": 0.50},
    "cnn": {"medium": 0.40, "high": 0.70},
}


def read_transcript(direct_text: str | None, text_file: Path | None) -> str:
    if direct_text is not None and text_file is not None:
        raise ValueError("Use either --transcript or --transcript-file, not both")
    if text_file is not None:
        return text_file.read_text(encoding="utf-8-sig").strip()
    return (direct_text or "").strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio recording to process")
    parser.add_argument("--emotion-model", choices=["zh_svm", "svm", "cnn"], default="zh_svm")
    parser.add_argument("--model", type=Path, default=None, help="Optional model path")
    parser.add_argument("--transcript", type=str, default=None, help="Optional transcript text")
    parser.add_argument("--transcript-file", type=Path, default=None, help="UTF-8 transcript file")
    parser.add_argument(
        "--medium-threshold",
        type=float,
        default=None,
        help="Override the model-specific medium threshold",
    )
    parser.add_argument(
        "--high-threshold",
        type=float,
        default=None,
        help="Override the model-specific high threshold",
    )
    parser.add_argument("--wait-seconds", type=float, default=0, help="Time spent in queue")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=None, help="Optional combined JSON result")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transcript = read_transcript(args.transcript, args.transcript_file)
    defaults = MODEL_THRESHOLDS[args.emotion_model]
    medium_threshold = (
        args.medium_threshold if args.medium_threshold is not None else defaults["medium"]
    )
    high_threshold = args.high_threshold if args.high_threshold is not None else defaults["high"]

    if args.emotion_model == "zh_svm":
        from predict_emotion_zh import predict_emotion_zh

        prediction = predict_emotion_zh(
            args.audio,
            model_path=args.model,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
            device_name=args.device,
        )
    elif args.emotion_model == "svm":
        from predict_emotion import predict_emotion

        prediction = predict_emotion(
            args.audio,
            model_path=args.model,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
        )
    else:
        from predict_emotion_cnn import predict_emotion_cnn

        prediction = predict_emotion_cnn(
            args.audio,
            model_path=args.model,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
            device_name=args.device,
        )

    routing = route_call(
        prediction,
        transcript=transcript,
        wait_seconds=args.wait_seconds,
        medium_threshold=medium_threshold,
        high_threshold=high_threshold,
    )
    result = {
        "emotion_model": args.emotion_model,
        "emotion_prediction": prediction,
        "transcript": transcript,
        "routing": routing,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
