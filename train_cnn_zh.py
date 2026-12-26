"""Train a Chinese log-Mel CNN on the existing EmotionTalk splits.

Uses waveform augmentation, SpecAugment, class-weighted loss and validation
macro-F1 early stopping from train_cnn. Never overwrites the English checkpoint.
"""
import sys
from pathlib import Path

from train_cnn import main, parse_args


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    # Defaults precede user arguments so explicit command-line options win.
    sys.argv[1:1] = [
        "--metadata", str(root / "data/emotiontalk_processed/metadata.csv"),
        "--results-dir", str(root / "results/emotiontalk_cnn_v2"),
        "--models-dir", str(root / "models/cnn_zh_v2"),
        "--checkpoint-name", "cnn_logmel_zh.pt",
        "--class-weight-power", "0.5",
        "--learning-rate", "0.0003",
        "--label-smoothing", "0.02",
    ]
    args = parse_args()
    if args.checkpoint_name != "cnn_logmel_zh.pt":
        raise SystemExit("Chinese training must use cnn_logmel_zh.pt")
    main(args)
