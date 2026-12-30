"""Verify processed emotion data structure and speaker-independent splits."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
PROCESSED = DATA_ROOT / "processed"
METADATA = PROCESSED / "metadata.csv"


def main() -> None:
    with METADATA.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows, "metadata.csv is empty"
    speakers: dict[tuple[str, str], set[str]] = defaultdict(set)
    outputs: set[str] = set()
    missing: list[str] = []
    bad_format: list[str] = []

    for row in rows:
        speakers[(row["dataset"], row["speaker_id"])].add(row["split"])
        assert row["emotion"] in {"neutral", "angry", "sad", "fearful"}
        assert row["output_path"] not in outputs, f"Duplicate output: {row['output_path']}"
        outputs.add(row["output_path"])
        path = DATA_ROOT / row["output_path"]
        if not path.is_file():
            missing.append(path.as_posix())
            continue
        info = sf.info(path)
        if info.samplerate != 16_000 or info.channels != 1 or info.subtype != "PCM_16":
            bad_format.append(f"{path}: {info.samplerate} Hz, {info.channels} ch, {info.subtype}")

    leakage = {key: splits for key, splits in speakers.items() if len(splits) != 1}
    audio_count = len(list((PROCESSED / "audio").rglob("*.wav")))

    assert not leakage, f"Speaker leakage detected: {leakage}"
    assert not missing, f"Missing outputs: {missing[:10]}"
    assert not bad_format, f"Unexpected audio formats: {bad_format[:10]}"
    assert audio_count == len(rows), f"Audio/metadata mismatch: {audio_count} vs {len(rows)}"

    print(f"Verified {len(rows)} audio files.")
    print(f"Verified {len(speakers)} dataset-specific speakers with no split leakage.")
    print("All outputs are 16 kHz, mono, PCM 16-bit WAV.")


if __name__ == "__main__":
    main()
