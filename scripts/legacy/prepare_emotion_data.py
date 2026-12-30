"""Prepare CREMA-D and RAVDESS for four-class speech emotion recognition.

Outputs 16 kHz mono PCM WAV files, speaker-independent train/val/test splits,
metadata.csv, split_speakers.json, and statistics.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16_000
LABEL_TO_ID = {"neutral": 0, "angry": 1, "sad": 2, "fearful": 3}
CREMA_EMOTIONS = {"NEU": "neutral", "ANG": "angry", "SAD": "sad", "FEA": "fearful"}
RAVDESS_EMOTIONS = {"01": "neutral", "04": "sad", "05": "angry", "06": "fearful"}


@dataclass(frozen=True)
class AudioItem:
    dataset: str
    source_path: Path
    source_file: str
    speaker_id: str
    emotion: str
    intensity: str


def parse_crema(path: Path) -> AudioItem | None:
    """Parse names such as 1001_IEO_ANG_HI.wav."""
    parts = path.stem.split("_")
    if len(parts) != 4:
        return None
    speaker, _sentence, emotion_code, intensity = parts
    emotion = CREMA_EMOTIONS.get(emotion_code)
    if emotion is None:
        return None
    return AudioItem("crema_d", path, path.name, speaker, emotion, intensity)


def parse_ravdess(path: Path) -> AudioItem | None:
    """Parse names such as 03-01-05-02-01-01-24.wav."""
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None
    modality, channel, emotion_code, intensity, _statement, _repetition, actor = parts
    if modality != "03" or channel != "01":
        return None
    emotion = RAVDESS_EMOTIONS.get(emotion_code)
    if emotion is None:
        return None
    intensity_name = {"01": "normal", "02": "strong"}.get(intensity, intensity)
    return AudioItem("ravdess", path, path.name, actor, emotion, intensity_name)


def find_crema_audio(data_root: Path) -> Path:
    candidates = [
        data_root / "raw" / "crema_d" / "kaggle" / "AudioWAV",
        data_root / "raw" / "crema_d" / "AudioWAV",
        data_root / "raw" / "crema_d" / "repository" / "AudioWAV",
    ]
    for candidate in candidates:
        wavs = list(candidate.glob("*.wav")) if candidate.is_dir() else []
        # LFS pointer files are about 130 bytes; valid CREMA-D WAV files are much larger.
        valid = [p for p in wavs if p.stat().st_size > 1_000]
        if len(valid) >= 7_000:
            return candidate
    raise FileNotFoundError("Could not find a complete CREMA-D AudioWAV directory.")


def find_ravdess_audio(data_root: Path) -> Path:
    candidates = [
        data_root / "raw" / "ravdess" / "audio_speech",
        data_root / "raw" / "ravdess" / "Audio_Speech_Actors_01-24",
    ]
    for candidate in candidates:
        if candidate.is_dir() and len(list(candidate.rglob("*.wav"))) >= 1_400:
            return candidate
    raise FileNotFoundError("Could not find the extracted RAVDESS speech directory.")


def collect_items(data_root: Path) -> list[AudioItem]:
    crema_dir = find_crema_audio(data_root)
    ravdess_dir = find_ravdess_audio(data_root)

    items: list[AudioItem] = []
    for path in sorted(crema_dir.glob("*.wav")):
        item = parse_crema(path)
        if item is not None:
            items.append(item)
    for path in sorted(ravdess_dir.rglob("*.wav")):
        item = parse_ravdess(path)
        if item is not None:
            items.append(item)
    return items


def assign_speaker_splits(items: Iterable[AudioItem], seed: int) -> dict[tuple[str, str], str]:
    speakers: dict[str, set[str]] = defaultdict(set)
    for item in items:
        speakers[item.dataset].add(item.speaker_id)

    mapping: dict[tuple[str, str], str] = {}
    for dataset, speaker_set in sorted(speakers.items()):
        ordered = sorted(speaker_set)
        rng = random.Random(seed + sum(ord(ch) for ch in dataset))
        rng.shuffle(ordered)
        n = len(ordered)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        n_train = min(max(n_train, 1), n - 2)
        n_val = min(max(n_val, 1), n - n_train - 1)
        for speaker in ordered[:n_train]:
            mapping[(dataset, speaker)] = "train"
        for speaker in ordered[n_train : n_train + n_val]:
            mapping[(dataset, speaker)] = "val"
        for speaker in ordered[n_train + n_val :]:
            mapping[(dataset, speaker)] = "test"
    return mapping


def load_and_resample(path: Path) -> tuple[np.ndarray, int, int]:
    audio, original_sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError(f"Empty audio: {path}")
    mono = audio.mean(axis=1, dtype=np.float32)
    if original_sr != TARGET_SR:
        divisor = math.gcd(int(original_sr), TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // divisor, int(original_sr) // divisor).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0)
    return mono, int(original_sr), int(audio.shape[1])


def process_one(
    item: AudioItem,
    split: str,
    output_root: Path,
    data_root: Path,
    overwrite: bool,
) -> dict[str, object]:
    target = output_root / "audio" / split / item.dataset / item.speaker_id / item.source_file
    target.parent.mkdir(parents=True, exist_ok=True)

    original_sr: int
    original_channels: int
    if target.exists() and not overwrite:
        info = sf.info(target)
        if info.samplerate != TARGET_SR or info.channels != 1:
            raise ValueError(f"Existing output has an unexpected format: {target}")
        original_info = sf.info(item.source_path)
        original_sr = int(original_info.samplerate)
        original_channels = int(original_info.channels)
        duration = float(info.frames / info.samplerate)
    else:
        mono, original_sr, original_channels = load_and_resample(item.source_path)
        sf.write(target, mono, TARGET_SR, subtype="PCM_16")
        duration = float(len(mono) / TARGET_SR)

    return {
        "dataset": item.dataset,
        "source_file": item.source_file,
        "source_path": item.source_path.relative_to(data_root).as_posix(),
        "output_path": target.relative_to(data_root).as_posix(),
        "speaker_id": item.speaker_id,
        "emotion": item.emotion,
        "label": LABEL_TO_ID[item.emotion],
        "intensity": item.intensity,
        "split": split,
        "sample_rate": TARGET_SR,
        "duration_sec": round(duration, 4),
        "original_sample_rate": original_sr,
        "original_channels": original_channels,
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "dataset",
        "source_file",
        "source_path",
        "output_path",
        "speaker_id",
        "emotion",
        "label",
        "intensity",
        "split",
        "sample_rate",
        "duration_sec",
        "original_sample_rate",
        "original_channels",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_statistics(rows: list[dict[str, object]]) -> dict[str, object]:
    by_split = Counter(str(row["split"]) for row in rows)
    by_dataset = Counter(str(row["dataset"]) for row in rows)
    by_emotion = Counter(str(row["emotion"]) for row in rows)
    matrix = Counter((str(row["split"]), str(row["emotion"])) for row in rows)
    durations = [float(row["duration_sec"]) for row in rows]
    return {
        "total_items": len(rows),
        "target_sample_rate": TARGET_SR,
        "label_to_id": LABEL_TO_ID,
        "by_split": dict(sorted(by_split.items())),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_emotion": dict(sorted(by_emotion.items())),
        "split_emotion": {
            split: {emotion: matrix[(split, emotion)] for emotion in LABEL_TO_ID}
            for split in ("train", "val", "test")
        },
        "duration_hours": round(sum(durations) / 3600.0, 4),
        "duration_seconds_min": round(min(durations), 4),
        "duration_seconds_max": round(max(durations), 4),
        "duration_seconds_mean": round(sum(durations) / len(durations), 4),
    }


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=script_dir / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_root = (args.output_dir or (data_root / "processed")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    items = collect_items(data_root)
    split_map = assign_speaker_splits(items, args.seed)
    print(f"Selected {len(items)} four-class audio files.")

    rows: list[dict[str, object]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                process_one,
                item,
                split_map[(item.dataset, item.speaker_id)],
                output_root,
                data_root,
                args.overwrite,
            ): item
            for item in items
        }
        for index, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:  # retain all failures for a useful final report
                errors.append(f"{item.source_path}: {exc}")
            if index % 250 == 0 or index == len(futures):
                print(f"Processed {index}/{len(futures)}")

    if errors:
        error_path = output_root / "processing_errors.txt"
        error_path.write_text("\n".join(errors), encoding="utf-8")
        raise RuntimeError(f"{len(errors)} files failed; see {error_path}")

    rows.sort(key=lambda row: (str(row["split"]), str(row["dataset"]), str(row["speaker_id"]), str(row["source_file"])))
    write_csv(rows, output_root / "metadata.csv")

    split_speakers: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for (dataset, speaker), split in sorted(split_map.items()):
        split_speakers[dataset][split].append(speaker)
    with (output_root / "split_speakers.json").open("w", encoding="utf-8") as handle:
        json.dump(split_speakers, handle, ensure_ascii=False, indent=2)

    statistics = build_statistics(rows)
    with (output_root / "statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(statistics, handle, ensure_ascii=False, indent=2)

    print(json.dumps(statistics, ensure_ascii=False, indent=2))
    print(f"Metadata: {output_root / 'metadata.csv'}")


if __name__ == "__main__":
    main()
