"""Extract utterance-level emotion2vec+ embeddings for EmotionTalk audio."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def import_dependencies():
    try:
        import torch
        from funasr import AutoModel
    except ImportError as exc:
        raise SystemExit(
            "Missing emotion2vec dependencies. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install -r requirements/requirements-emotiontalk.txt"
        ) from exc
    return torch, AutoModel


def read_metadata(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"output_path", "emotion", "label", "split", "group_id", "speaker_id"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Metadata must contain columns: {sorted(required)}")
    return rows


def cache_path(cache_dir: Path, output_path: str) -> Path:
    digest = hashlib.sha1(output_path.encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{digest}.npy"


def extract_one(model: Any, audio_path: Path) -> np.ndarray:
    result = model.generate(
        input=str(audio_path),
        granularity="utterance",
        extract_embedding=True,
    )
    if not isinstance(result, list) or not result or not isinstance(result[0], dict):
        raise ValueError(f"Unexpected emotion2vec result for {audio_path}: {type(result)!r}")
    if "feats" not in result[0]:
        raise ValueError(f"emotion2vec result has no 'feats' for {audio_path}")
    embedding = np.asarray(result[0]["feats"], dtype=np.float32).squeeze()
    if embedding.ndim != 1 or embedding.size == 0:
        raise ValueError(f"Expected 1-D utterance embedding, got {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError(f"Embedding contains NaN or inf: {audio_path}")
    return embedding


def save_cache(path: Path, embedding: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, embedding)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=script_dir / "data" / "emotiontalk_processed" / "metadata.csv",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=script_dir / "data" / "emotiontalk_features",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", default="iic/emotion2vec_plus_base")
    parser.add_argument("--hub", choices=["ms", "modelscope", "hf", "huggingface"], default="ms")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test sample limit")
    parser.add_argument("--overwrite-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    torch, AutoModel = import_dependencies()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    metadata_path = args.metadata.resolve()
    data_root = metadata_path.parent.parent
    features_dir = args.features_dir.resolve()
    cache_dir = features_dir / "cache"
    features_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output.resolve() if args.output else features_dir / (
        "emotion2vec_features_smoke.npz" if args.limit is not None else "emotion2vec_features.npz"
    )

    rows = read_metadata(metadata_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Device: {device}")
    print(f"Model: {args.model} (hub={args.hub})")
    print(f"Samples: {len(rows)}")
    print("Loading emotion2vec model; the first run downloads model weights...", flush=True)
    model = AutoModel(
        model=args.model,
        hub=args.hub,
        device=device,
        disable_update=True,
    )

    started = time.perf_counter()
    embeddings: list[np.ndarray] = []
    expected_dimension: int | None = None
    for index, row in enumerate(rows, start=1):
        audio_path = data_root / Path(row["output_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        cached = cache_path(cache_dir, row["output_path"])
        if cached.is_file() and not args.overwrite_cache:
            embedding = np.load(cached, allow_pickle=False).astype(np.float32, copy=False)
        else:
            embedding = extract_one(model, audio_path)
            save_cache(cached, embedding)
        embedding = np.asarray(embedding, dtype=np.float32).squeeze()
        if embedding.ndim != 1 or not np.isfinite(embedding).all():
            raise ValueError(f"Invalid cached embedding {cached}: {embedding.shape}")
        if expected_dimension is None:
            expected_dimension = int(embedding.size)
        elif embedding.size != expected_dimension:
            raise ValueError(
                f"Embedding dimension changed at {audio_path}: "
                f"expected {expected_dimension}, got {embedding.size}"
            )
        embeddings.append(embedding)
        if index == 1 or index % 50 == 0 or index == len(rows):
            elapsed = time.perf_counter() - started
            print(f"[{index}/{len(rows)}] dimension={embedding.size}, elapsed={elapsed:.1f}s", flush=True)

    matrix = np.stack(embeddings).astype(np.float32, copy=False)
    np.savez_compressed(
        output_path,
        X=matrix,
        y=np.asarray([int(row["label"]) for row in rows], dtype=np.int64),
        split=np.asarray([row["split"] for row in rows]),
        emotion=np.asarray([row["emotion"] for row in rows]),
        group_id=np.asarray([row["group_id"] for row in rows]),
        speaker_id=np.asarray([row["speaker_id"] for row in rows]),
        output_path=np.asarray([row["output_path"] for row in rows]),
        transcript=np.asarray([row.get("transcript", "") for row in rows]),
    )
    summary = {
        "model": args.model,
        "hub": args.hub,
        "device": device,
        "num_samples": int(matrix.shape[0]),
        "embedding_dimension": int(matrix.shape[1]),
        "feature_shape": list(matrix.shape),
        "processing_seconds": round(time.perf_counter() - started, 3),
        "output": output_path.as_posix(),
    }
    summary_name = "emotion2vec_summary_smoke.json" if args.limit is not None else "emotion2vec_summary.json"
    (features_dir / summary_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
