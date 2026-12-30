"""Extract openSMILE eGeMAPSv02 functionals from processed emotion audio.

The script reads ``data/processed/metadata.csv`` and writes a compact NPZ
feature matrix plus aligned metadata. Per-file feature caches make reruns
resume safely after interruption.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np


THREAD_LOCAL = threading.local()


def import_opensmile():
    try:
        import opensmile
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'opensmile'. Install it with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install opensmile"
        ) from exc
    return opensmile


def get_smile():
    """Return one openSMILE instance per worker thread."""
    if not hasattr(THREAD_LOCAL, "smile"):
        opensmile = import_opensmile()
        THREAD_LOCAL.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return THREAD_LOCAL.smile


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset", "speaker_id", "emotion", "label", "split", "output_path"}
    if not rows:
        raise ValueError(f"Metadata is empty: {path}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    return rows


def cache_path_for(row: dict[str, str], audio_path: Path, cache_root: Path) -> Path:
    # Dataset and speaker directories prevent filename collisions across corpora.
    return cache_root / row["dataset"] / row["speaker_id"] / f"{audio_path.stem}.npy"


def load_valid_cache(path: Path, expected_dim: int | None) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        vector = np.load(path, allow_pickle=False)
    except Exception:
        return None
    if vector.ndim != 1 or vector.size == 0:
        return None
    if expected_dim is not None and vector.shape[0] != expected_dim:
        return None
    if not np.isfinite(vector).all():
        return None
    return vector.astype(np.float32, copy=False)


def atomic_save_npy(path: Path, vector: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, vector, allow_pickle=False)
    os.replace(temporary, path)


def extract_one(
    index: int,
    row: dict[str, str],
    data_root: Path,
    cache_root: Path,
    expected_dim: int | None,
    overwrite_cache: bool,
) -> tuple[int, np.ndarray, list[str] | None, bool]:
    audio_path = data_root / row["output_path"]
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    cache_path = cache_path_for(row, audio_path, cache_root)
    if not overwrite_cache:
        cached = load_valid_cache(cache_path, expected_dim)
        if cached is not None:
            return index, cached, None, True

    smile = get_smile()
    frame = smile.process_file(str(audio_path))
    if len(frame) != 1:
        raise ValueError(f"Expected one functional feature row, received {len(frame)}")
    vector = frame.to_numpy(dtype=np.float32, copy=True)[0]
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Extracted feature vector contains invalid values")
    names = [str(column) for column in frame.columns]
    atomic_save_npy(cache_path, vector)
    return index, vector, names, False


def write_feature_metadata(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames = ["feature_index", *rows[0].keys()]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow({"feature_index": index, **row})


def save_npz(
    path: Path,
    features: np.ndarray,
    rows: list[dict[str, str]],
    feature_names: list[str],
) -> None:
    np.savez_compressed(
        path,
        X=features.astype(np.float32, copy=False),
        y=np.asarray([int(row["label"]) for row in rows], dtype=np.int64),
        feature_names=np.asarray(feature_names, dtype=str),
        emotion=np.asarray([row["emotion"] for row in rows], dtype=str),
        split=np.asarray([row["split"] for row in rows], dtype=str),
        dataset=np.asarray([row["dataset"] for row in rows], dtype=str),
        speaker_id=np.asarray([row["speaker_id"] for row in rows], dtype=str),
        output_path=np.asarray([row["output_path"] for row in rows], dtype=str),
    )


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=script_dir / "data",
        help="Data directory containing processed/metadata.csv.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional metadata CSV path; defaults to DATA_ROOT/processed/metadata.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Feature output directory; defaults to DATA_ROOT/features.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel extraction workers.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N rows, useful for a smoke test.",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Recompute features even when valid per-file caches exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    metadata_path = (args.metadata or (data_root / "processed" / "metadata.csv")).resolve()
    output_dir = (args.output_dir or (data_root / "features")).resolve()
    cache_root = output_dir / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fail early with a clear install message before starting worker threads.
    opensmile = import_opensmile()
    print(f"openSMILE Python package: {getattr(opensmile, '__version__', 'unknown')}")

    rows = read_metadata(metadata_path)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]
    print(f"Metadata rows: {len(rows)}")

    features: list[np.ndarray | None] = [None] * len(rows)
    feature_names: list[str] | None = None
    expected_dim: int | None = None
    failures: list[str] = []
    cache_hits = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_map = {
            executor.submit(
                extract_one,
                index,
                row,
                data_root,
                cache_root,
                expected_dim,
                args.overwrite_cache,
            ): (index, row)
            for index, row in enumerate(rows)
        }

        for completed, future in enumerate(as_completed(future_map), start=1):
            index, row = future_map[future]
            try:
                returned_index, vector, names, from_cache = future.result()
                features[returned_index] = vector
                if names is not None:
                    if feature_names is None:
                        feature_names = names
                        expected_dim = len(names)
                    elif names != feature_names:
                        raise ValueError("Inconsistent feature names across files")
                if expected_dim is None:
                    expected_dim = int(vector.shape[0])
                if vector.shape[0] != expected_dim:
                    raise ValueError(f"Unexpected feature dimension: {vector.shape[0]} vs {expected_dim}")
                cache_hits += int(from_cache)
            except Exception as exc:
                failures.append(f"row={index}, file={row.get('output_path')}: {exc}")

            if completed % 100 == 0 or completed == len(future_map):
                print(
                    f"Processed {completed}/{len(future_map)} "
                    f"(cache hits: {cache_hits}, failures: {len(failures)})",
                    flush=True,
                )

    if failures:
        failure_path = output_dir / "egemaps_failures.txt"
        failure_path.write_text("\n".join(failures), encoding="utf-8")
        raise RuntimeError(f"{len(failures)} files failed; see {failure_path}")
    if any(vector is None for vector in features):
        raise RuntimeError("Some feature rows are missing despite no recorded failure")

    matrix = np.stack([vector for vector in features if vector is not None]).astype(np.float32)
    if feature_names is None:
        # All rows came from cache. Recover canonical names from the configured feature set.
        names = list(get_smile().feature_names)
        feature_names = [str(name) for name in names]
    if matrix.shape[1] != len(feature_names):
        raise RuntimeError(
            f"Feature dimension mismatch: matrix has {matrix.shape[1]}, names has {len(feature_names)}"
        )

    npz_path = output_dir / "egemaps_features.npz"
    save_npz(npz_path, matrix, rows, feature_names)
    write_feature_metadata(rows, output_dir / "feature_metadata.csv")
    (output_dir / "feature_names.json").write_text(
        json.dumps(feature_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "feature_set": "eGeMAPSv02",
        "feature_level": "Functionals",
        "num_samples": int(matrix.shape[0]),
        "num_features": int(matrix.shape[1]),
        "dtype": str(matrix.dtype),
        "cache_hits": cache_hits,
        "metadata": metadata_path.as_posix(),
    }
    (output_dir / "egemaps_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {npz_path}")


if __name__ == "__main__":
    main()
