#!/usr/bin/env python3
"""Prepare CREMA-D and RAVDESS for four-class speech emotion recognition.

The script:
1. Parses dataset-specific filenames.
2. Keeps neutral, angry, sad, and fearful samples.
3. Splits speakers into train/validation/test sets independently per dataset.
4. Converts audio to mono 16 kHz PCM-16 WAV.
5. Writes metadata.csv, speaker_splits.csv, and stats.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


LABELS = {
    "neutral": 0,
    "angry": 1,
    "sad": 2,
    "fearful": 3,
}

CREMA_EMOTIONS = {
    "NEU": "neutral",
    "ANG": "angry",
    "SAD": "sad",
    "FEA": "fearful",
}

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
}

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    dataset: str
    speaker_id: str
    emotion: str
    source_path: Path
    source_filename: str
    intensity: str


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parents[1]
    data_dir = project_dir / "data"

    parser = argparse.ArgumentParser(
        description="Prepare CREMA-D and RAVDESS for four-class emotion recognition."
    )
    parser.add_argument(
        "--crema-dir",
        type=Path,
        default=data_dir / "raw" / "crema_d" / "kaggle" / "AudioWAV",
        help="Directory containing CREMA-D WAV files.",
    )
    parser.add_argument(
        "--ravdess-dir",
        type=Path,
        default=data_dir / "raw" / "ravdess" / "audio_speech",
        help="RAVDESS root directory containing Actor_XX folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_dir / "processed",
        help="Output directory.",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite already processed WAV files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate discovery and speaker splitting without writing output.",
    )
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Optional sample limit for smoke tests only.",
    )
    return parser.parse_args()


def discover_crema(root: Path) -> list[Sample]:
    if not root.is_dir():
        raise FileNotFoundError(f"CREMA-D directory does not exist: {root}")

    samples: list[Sample] = []
    invalid: list[str] = []
    for path in sorted(root.glob("*.wav")):
        parts = path.stem.split("_")
        if len(parts) != 4:
            invalid.append(path.name)
            continue
        speaker, _sentence, emotion_code, intensity = parts
        emotion = CREMA_EMOTIONS.get(emotion_code)
        if emotion is None:
            continue
        samples.append(
            Sample(
                dataset="crema_d",
                speaker_id=speaker,
                emotion=emotion,
                source_path=path.resolve(),
                source_filename=path.name,
                intensity=intensity,
            )
        )

    if invalid:
        preview = ", ".join(invalid[:5])
        raise ValueError(f"Invalid CREMA-D filenames ({len(invalid)}): {preview}")
    if not samples:
        raise RuntimeError(f"No matching CREMA-D samples found under {root}")
    return samples


def discover_ravdess(root: Path) -> list[Sample]:
    if not root.is_dir():
        raise FileNotFoundError(f"RAVDESS directory does not exist: {root}")

    samples: list[Sample] = []
    invalid: list[str] = []
    for path in sorted(root.rglob("*.wav")):
        parts = path.stem.split("-")
        if len(parts) != 7:
            invalid.append(path.name)
            continue
        modality, channel, emotion_code, intensity, _statement, _repeat, actor = parts
        if modality != "03" or channel != "01":
            continue
        emotion = RAVDESS_EMOTIONS.get(emotion_code)
        if emotion is None:
            continue
        samples.append(
            Sample(
                dataset="ravdess",
                speaker_id=actor,
                emotion=emotion,
                source_path=path.resolve(),
                source_filename=path.name,
                intensity=intensity,
            )
        )

    if invalid:
        preview = ", ".join(invalid[:5])
        raise ValueError(f"Invalid RAVDESS filenames ({len(invalid)}): {preview}")
    if not samples:
        raise RuntimeError(f"No matching RAVDESS samples found under {root}")
    return samples


def validate_ratios(train_ratio: float, val_ratio: float) -> float:
    if not 0 < train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0 < val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0:
        raise ValueError("train ratio + validation ratio must be less than 1")
    return test_ratio


def speaker_balanced_limit(samples: list[Sample], limit: int) -> list[Sample]:
    """Select a small deterministic subset without collapsing to one speaker."""
    queues: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        queues[sample.speaker_id].append(sample)

    selected: list[Sample] = []
    speakers = sorted(queues)
    offset = 0
    while len(selected) < limit:
        added = False
        for speaker in speakers:
            queue = queues[speaker]
            if offset < len(queue):
                selected.append(queue[offset])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        offset += 1
    return selected


def allocate_speaker_splits(
    samples: Iterable[Sample], train_ratio: float, val_ratio: float, seed: int
) -> dict[tuple[str, str], str]:
    by_dataset: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        by_dataset[sample.dataset].add(sample.speaker_id)

    result: dict[tuple[str, str], str] = {}
    for dataset in sorted(by_dataset):
        speakers = sorted(by_dataset[dataset])
        dataset_seed = seed + sum(ord(char) for char in dataset)
        random.Random(dataset_seed).shuffle(speakers)

        count = len(speakers)
        train_count = max(1, int(round(count * train_ratio)))
        val_count = max(1, int(round(count * val_ratio)))
        if train_count + val_count >= count:
            val_count = max(1, count - train_count - 1)
        test_count = count - train_count - val_count
        if test_count < 1:
            raise ValueError(f"Not enough {dataset} speakers for three splits")

        boundaries = {
            "train": speakers[:train_count],
            "val": speakers[train_count : train_count + val_count],
            "test": speakers[train_count + val_count :],
        }
        for split, split_speakers in boundaries.items():
            for speaker in split_speakers:
                result[(dataset, speaker)] = split

    return result


def verify_no_speaker_leakage(
    samples: Iterable[Sample], split_map: dict[tuple[str, str], str]
) -> None:
    observed: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sample in samples:
        key = (sample.dataset, sample.speaker_id)
        observed[key].add(split_map[key])
    leaked = {key: splits for key, splits in observed.items() if len(splits) != 1}
    if leaked:
        raise RuntimeError(f"Speaker leakage detected: {leaked}")


def convert_audio(source: Path, destination: Path, target_rate: int, overwrite: bool) -> dict:
    if destination.exists() and not overwrite:
        info = sf.info(destination)
        if info.samplerate != target_rate or info.channels != 1:
            raise RuntimeError(
                f"Existing output has wrong format: {destination} "
                f"({info.samplerate} Hz, {info.channels} channels)"
            )
        source_info = sf.info(source)
        return {
            "original_sample_rate": source_info.samplerate,
            "original_channels": source_info.channels,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "num_frames": info.frames,
            "duration_sec": info.frames / info.samplerate,
        }

    audio, original_rate = sf.read(source, dtype="float32", always_2d=True)
    original_channels = audio.shape[1]
    mono = np.mean(audio, axis=1, dtype=np.float32)

    if original_rate != target_rate:
        divisor = gcd(original_rate, target_rate)
        mono = resample_poly(
            mono,
            up=target_rate // divisor,
            down=original_rate // divisor,
        ).astype(np.float32, copy=False)

    mono = np.clip(mono, -1.0, 1.0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, mono, target_rate, subtype="PCM_16")

    return {
        "original_sample_rate": original_rate,
        "original_channels": original_channels,
        "sample_rate": target_rate,
        "channels": 1,
        "num_frames": int(mono.shape[0]),
        "duration_sec": float(mono.shape[0] / target_rate),
    }


def relative_posix(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_stats(metadata: list[dict], split_map: dict[tuple[str, str], str], args: argparse.Namespace) -> dict:
    counts_by_dataset = Counter(row["dataset"] for row in metadata)
    counts_by_split = Counter(row["split"] for row in metadata)
    counts_by_emotion = Counter(row["emotion"] for row in metadata)
    counts_by_dataset_split_emotion = Counter(
        (row["dataset"], row["split"], row["emotion"]) for row in metadata
    )
    speaker_counts = Counter(split_map.values())

    return {
        "configuration": {
            "sample_rate": args.sample_rate,
            "seed": args.seed,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
            "labels": LABELS,
        },
        "total_samples": len(metadata),
        "sample_counts": {
            "by_dataset": dict(sorted(counts_by_dataset.items())),
            "by_split": dict(sorted(counts_by_split.items())),
            "by_emotion": dict(sorted(counts_by_emotion.items())),
            "by_dataset_split_emotion": {
                f"{dataset}/{split}/{emotion}": count
                for (dataset, split, emotion), count in sorted(
                    counts_by_dataset_split_emotion.items()
                )
            },
        },
        "speaker_counts": dict(sorted(speaker_counts.items())),
    }


def print_discovery_summary(samples: list[Sample], split_map: dict[tuple[str, str], str]) -> None:
    sample_counts = Counter((sample.dataset, sample.emotion) for sample in samples)
    speaker_counts = Counter((dataset, split) for (dataset, _speaker), split in split_map.items())

    print("Discovered four-class samples:")
    for (dataset, emotion), count in sorted(sample_counts.items()):
        print(f"  {dataset:8s} {emotion:8s}: {count}")
    print("Speaker splits:")
    for (dataset, split), count in sorted(speaker_counts.items()):
        print(f"  {dataset:8s} {split:5s}: {count}")


def main() -> int:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio)

    crema_samples = discover_crema(args.crema_dir)
    ravdess_samples = discover_ravdess(args.ravdess_dir)
    if args.limit_per_dataset is not None:
        if args.limit_per_dataset <= 0:
            raise ValueError("--limit-per-dataset must be positive")
        crema_samples = speaker_balanced_limit(crema_samples, args.limit_per_dataset)
        ravdess_samples = speaker_balanced_limit(ravdess_samples, args.limit_per_dataset)

    samples = sorted(
        crema_samples + ravdess_samples,
        key=lambda item: (item.dataset, item.speaker_id, item.source_filename),
    )
    split_map = allocate_speaker_splits(
        samples, args.train_ratio, args.val_ratio, args.seed
    )
    verify_no_speaker_leakage(samples, split_map)
    print_discovery_summary(samples, split_map)

    if args.dry_run:
        print("Dry run complete; no files were written.")
        return 0

    output_dir = args.output_dir.resolve()
    audio_root = output_dir / "audio"
    metadata: list[dict] = []
    total = len(samples)

    for index, sample in enumerate(samples, start=1):
        split = split_map[(sample.dataset, sample.speaker_id)]
        destination = (
            audio_root
            / split
            / sample.dataset
            / sample.emotion
            / sample.source_filename
        )
        audio_info = convert_audio(
            sample.source_path, destination, args.sample_rate, args.overwrite
        )
        metadata.append(
            {
                "file_id": f"{sample.dataset}:{sample.source_path.stem}",
                "dataset": sample.dataset,
                "speaker_id": sample.speaker_id,
                "emotion": sample.emotion,
                "label": LABELS[sample.emotion],
                "intensity": sample.intensity,
                "split": split,
                "output_path": relative_posix(destination, output_dir),
                "source_path": str(sample.source_path),
                "original_sample_rate": audio_info["original_sample_rate"],
                "original_channels": audio_info["original_channels"],
                "sample_rate": audio_info["sample_rate"],
                "channels": audio_info["channels"],
                "num_frames": audio_info["num_frames"],
                "duration_sec": f"{audio_info['duration_sec']:.6f}",
            }
        )
        if index == 1 or index % 250 == 0 or index == total:
            print(f"Processed {index}/{total}")

    metadata_fields = [
        "file_id",
        "dataset",
        "speaker_id",
        "emotion",
        "label",
        "intensity",
        "split",
        "output_path",
        "source_path",
        "original_sample_rate",
        "original_channels",
        "sample_rate",
        "channels",
        "num_frames",
        "duration_sec",
    ]
    write_csv(output_dir / "metadata.csv", metadata_fields, metadata)

    split_rows = [
        {"dataset": dataset, "speaker_id": speaker, "split": split}
        for (dataset, speaker), split in sorted(split_map.items())
    ]
    write_csv(
        output_dir / "speaker_splits.csv",
        ["dataset", "speaker_id", "split"],
        split_rows,
    )

    stats = build_stats(metadata, split_map, args)
    with (output_dir / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print(f"Metadata: {output_dir / 'metadata.csv'}")
    print(f"Statistics: {output_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
