"""Prepare the four-class Chinese EmotionTalk audio subset from Audio.tar.

The script reads annotations and WAV members directly from the TAR archive, so
the full 14.8 GB archive does not need to be extracted. Selected recordings are
converted to 16 kHz mono PCM16 and official group-based splits are retained.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tarfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16_000
LABEL_NAMES = ["neutral", "angry", "sad", "fearful"]
LABEL_TO_ID = {name: index for index, name in enumerate(LABEL_NAMES)}
EMOTION_ALIASES = {
    "neutral": "neutral",
    "angry": "angry",
    "anger": "angry",
    "sad": "sad",
    "fear": "fearful",
    "fearful": "fearful",
}
VALIDATION_GROUPS = {"G00001", "G00012"}
TEST_GROUPS = {"G00003", "G00015"}


def normalize_emotion(value: Any) -> str | None:
    return EMOTION_ALIASES.get(str(value).strip().casefold())


def official_split(group_id: str) -> str:
    if group_id in VALIDATION_GROUPS:
        return "val"
    if group_id in TEST_GROUPS:
        return "test"
    return "train"


def annotation_agreement(payload: dict[str, Any], target_emotion: str) -> tuple[float, int]:
    annotations = payload.get("data")
    if not isinstance(annotations, dict) or not annotations:
        return 0.0, 0
    labels = []
    for values in annotations.values():
        if isinstance(values, dict):
            raw_label = str(values.get("emotion", "")).strip().casefold()
            if raw_label:
                labels.append(EMOTION_ALIASES.get(raw_label, raw_label))
    if not labels:
        return 0.0, 0
    return labels.count(target_emotion) / len(labels), len(labels)


def parse_annotation(member_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    emotion = normalize_emotion(payload.get("emotion_result"))
    if emotion is None:
        return None
    file_path = str(payload.get("file_path", "")).replace("\\", "/").lstrip("/")
    path_parts = PurePosixPath(file_path).parts
    if len(path_parts) < 2 or not file_path.lower().endswith(".wav"):
        raise ValueError(f"Invalid file_path in {member_name}: {file_path!r}")
    group_id = path_parts[0]
    agreement, annotator_count = annotation_agreement(payload, emotion)
    paragraphs = payload.get("paragraphs") or {}
    return {
        "annotation_member": member_name,
        "source_file": file_path,
        "source_member": f"Audio/wav/{file_path}",
        "group_id": group_id,
        "speaker_id": str(payload.get("speaker_id", "")),
        "emotion": emotion,
        "label": LABEL_TO_ID[emotion],
        "split": official_split(group_id),
        "transcript": str(payload.get("content", "")).strip(),
        "start_time": float(paragraphs.get("startTime", 0.0) or 0.0),
        "end_time": float(paragraphs.get("endTime", 0.0) or 0.0),
        "annotator_agreement": agreement,
        "annotator_count": annotator_count,
    }


def load_selected_annotations(
    archive: tarfile.TarFile,
    members: list[tarfile.TarInfo],
    min_agreement: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_wavs: set[str] = set()
    for member in members:
        if not member.isfile() or not member.name.startswith("Audio/json/") or not member.name.endswith(".json"):
            continue
        source = archive.extractfile(member)
        if source is None:
            raise ValueError(f"Could not read annotation: {member.name}")
        payload = json.load(source)
        record = parse_annotation(member.name, payload)
        if record is None or record["annotator_agreement"] < min_agreement:
            continue
        if record["source_member"] in seen_wavs:
            raise ValueError(f"Duplicate WAV annotation: {record['source_member']}")
        seen_wavs.add(record["source_member"])
        records.append(record)
    records.sort(key=lambda item: item["source_file"])
    return records


def convert_audio(source: Any, output_path: Path) -> tuple[int, int, float]:
    raw_bytes = source.read()
    signal, sample_rate = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    if signal.shape[0] == 0:
        raise ValueError("Empty WAV member")
    original_channels = signal.shape[1]
    mono = signal.mean(axis=1, dtype=np.float32)
    if sample_rate != TARGET_SR:
        divisor = math.gcd(int(sample_rate), TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // divisor, int(sample_rate) // divisor).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, mono, TARGET_SR, subtype="PCM_16")
    return int(sample_rate), int(original_channels), len(mono) / TARGET_SR


def output_relative_path(record: dict[str, Any]) -> Path:
    source = PurePosixPath(record["source_file"])
    return Path("audio") / record["split"] / record["emotion"] / Path(*source.parts)


def write_metadata(records: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "dataset",
        "source_file",
        "source_member",
        "output_path",
        "group_id",
        "speaker_id",
        "emotion",
        "label",
        "split",
        "transcript",
        "start_time",
        "end_time",
        "annotator_agreement",
        "annotator_count",
        "sample_rate",
        "duration_sec",
        "original_sample_rate",
        "original_channels",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: record.get(field, "") for field in fields} for record in records)


def make_statistics(records: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    return {
        "dataset": "EmotionTalk",
        "labels": LABEL_NAMES,
        "sample_rate": TARGET_SR,
        "num_samples": len(records),
        "duration_hours": round(sum(float(row["duration_sec"]) for row in records) / 3600, 4),
        "by_split": dict(sorted(Counter(row["split"] for row in records).items())),
        "by_emotion": dict(sorted(Counter(row["emotion"] for row in records).items())),
        "by_split_and_emotion": {
            split: dict(sorted(Counter(row["emotion"] for row in records if row["split"] == split).items()))
            for split in ("train", "val", "test")
        },
        "groups": {
            split: sorted({row["group_id"] for row in records if row["split"] == split})
            for split in ("train", "val", "test")
        },
        "processing_seconds": round(elapsed, 3),
    }


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=script_dir / "data" / "raw" / "emotiontalk" / "Audio.tar",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "data" / "emotiontalk_processed",
    )
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=0.0,
        help="Optional fraction of annotators that must match emotion_result (0..1).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test sample limit.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_path = args.archive.resolve()
    output_dir = args.output_dir.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if not 0.0 <= args.min_agreement <= 1.0:
        raise ValueError("--min-agreement must be between 0 and 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"Indexing archive: {archive_path}", flush=True)
    with tarfile.open(archive_path, mode="r") as archive:
        members = archive.getmembers()
        member_by_name = {member.name: member for member in members if member.isfile()}
        records = load_selected_annotations(archive, members, args.min_agreement)
        if args.limit is not None:
            records = records[: args.limit]
        print(f"Selected four-class samples: {len(records)}", flush=True)

        completed: list[dict[str, Any]] = []
        for index, record in enumerate(records, start=1):
            relative_output = output_relative_path(record)
            output_path = output_dir / relative_output
            member = member_by_name.get(record["source_member"])
            if member is None:
                raise FileNotFoundError(f"WAV member missing: {record['source_member']}")

            if output_path.is_file() and not args.overwrite:
                info = sf.info(output_path)
                original_sample_rate = ""
                original_channels = ""
                duration_sec = info.frames / info.samplerate
            else:
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Could not read WAV member: {member.name}")
                original_sample_rate, original_channels, duration_sec = convert_audio(source, output_path)

            relative_to_data = output_path.relative_to(output_dir.parent).as_posix()
            completed.append(
                {
                    **record,
                    "dataset": "emotiontalk",
                    "output_path": relative_to_data,
                    "sample_rate": TARGET_SR,
                    "duration_sec": round(duration_sec, 4),
                    "original_sample_rate": original_sample_rate,
                    "original_channels": original_channels,
                }
            )
            if index == 1 or index % 100 == 0 or index == len(records):
                print(f"[{index}/{len(records)}] {record['emotion']} -> {output_path.name}", flush=True)

    elapsed = time.perf_counter() - started
    write_metadata(completed, output_dir / "metadata.csv")
    statistics = make_statistics(completed, elapsed)
    (output_dir / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(statistics, ensure_ascii=False, indent=2))
    print(f"Metadata: {output_dir / 'metadata.csv'}")


if __name__ == "__main__":
    main()
