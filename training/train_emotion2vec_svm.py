"""Train a class-weighted linear SVM on EmotionTalk emotion2vec embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np


LABEL_NAMES = ["neutral", "angry", "sad", "fearful"]
LABEL_IDS = list(range(len(LABEL_NAMES)))


def import_evaluation_dependencies() -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            log_loss,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependency. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install scikit-learn joblib matplotlib"
        ) from exc
    return locals()


def parse_c_values(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("C values must be positive comma-separated numbers")
    return values


def load_features(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"X", "y", "split", "group_id", "speaker_id", "output_path"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing arrays: {sorted(missing)}")
        data = {name: archive[name] for name in archive.files}
    if data["X"].ndim != 2 or data["X"].shape[0] != data["y"].shape[0]:
        raise ValueError(f"Invalid shapes: X={data['X'].shape}, y={data['y'].shape}")
    if not np.isfinite(data["X"]).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    if set(np.unique(data["y"]).tolist()) != set(LABEL_IDS):
        raise ValueError(f"Unexpected labels: {np.unique(data['y']).tolist()}")
    return data


def make_pipeline(deps: dict[str, Any], c_value: float, seed: int):
    base = deps["LinearSVC"](
        C=c_value,
        class_weight="balanced",
        dual="auto",
        max_iter=20_000,
        random_state=seed,
    )
    return deps["Pipeline"](
        [
            ("scaler", deps["StandardScaler"]()),
            ("svm", base),
        ]
    )


def softmax_probabilities(decision_scores: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(decision_scores, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exponent = np.exp(scaled)
    return exponent / exponent.sum(axis=1, keepdims=True)


def select_temperature(
    deps: dict[str, Any],
    decision_scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Choose temperature on validation log-loss without changing class labels."""
    candidates = np.logspace(-1.5, 1.5, 121)
    rows = [
        (
            float(temperature),
            float(
                deps["log_loss"](
                    labels,
                    softmax_probabilities(decision_scores, float(temperature)),
                    labels=LABEL_IDS,
                )
            ),
        )
        for temperature in candidates
    ]
    return min(rows, key=lambda item: item[1])


def evaluate(deps: dict[str, Any], truth: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    report = deps["classification_report"](
        truth,
        predicted,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "num_samples": int(truth.shape[0]),
        "accuracy": float(deps["accuracy_score"](truth, predicted)),
        "macro_f1": float(deps["f1_score"](truth, predicted, labels=LABEL_IDS, average="macro", zero_division=0)),
        "weighted_f1": float(deps["f1_score"](truth, predicted, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": deps["confusion_matrix"](truth, predicted, labels=LABEL_IDS).tolist(),
    }


def write_search(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    path: Path,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    fields = [
        "feature_index", "group_id", "speaker_id", "output_path", "true_label_id", "true_label",
        "predicted_label_id", "predicted_label", "correct", "confidence",
        *[f"prob_{name}" for name in LABEL_NAMES],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for local_index, feature_index in enumerate(indices):
            true_id = int(data["y"][feature_index])
            predicted_id = int(predicted[local_index])
            probability_row = probabilities[local_index]
            record: dict[str, Any] = {
                "feature_index": int(feature_index),
                "group_id": str(data["group_id"][feature_index]),
                "speaker_id": str(data["speaker_id"][feature_index]),
                "output_path": str(data["output_path"][feature_index]),
                "true_label_id": true_id,
                "true_label": LABEL_NAMES[true_id],
                "predicted_label_id": predicted_id,
                "predicted_label": LABEL_NAMES[predicted_id],
                "correct": int(true_id == predicted_id),
                "confidence": float(probability_row[predicted_id]),
            }
            record.update({f"prob_{name}": float(probability_row[i]) for i, name in enumerate(LABEL_NAMES)})
            writer.writerow(record)


def save_confusion_matrix(deps: dict[str, Any], truth: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    figure, axis = deps["plt"].subplots(figsize=(7.2, 6.2))
    deps["ConfusionMatrixDisplay"].from_predictions(
        truth,
        predicted,
        labels=LABEL_IDS,
        display_labels=LABEL_NAMES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("EmotionTalk emotion2vec + SVM")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    deps["plt"].close(figure)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=script_dir / "data" / "emotiontalk_features" / "emotion2vec_features.npz",
    )
    parser.add_argument("--models-dir", type=Path, default=script_dir / "models")
    parser.add_argument("--results-dir", type=Path, default=script_dir / "results" / "emotiontalk_svm")
    parser.add_argument("--c-values", type=parse_c_values, default=parse_c_values("0.01,0.1,1,10"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-model", default="iic/emotion2vec_plus_base")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    deps = import_evaluation_dependencies()
    data = load_features(args.features.resolve())
    features = data["X"].astype(np.float32, copy=False)
    labels = data["y"].astype(np.int64, copy=False)
    split = data["split"].astype(str)
    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Feature archive must contain train, val, and test samples")

    results_dir = args.results_dir.resolve()
    models_dir = args.models_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Features: {features.shape}")
    print(f"train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}")

    search_rows: list[dict[str, Any]] = []
    for index, c_value in enumerate(args.c_values, start=1):
        started = time.perf_counter()
        model = make_pipeline(deps, c_value, seed=args.seed)
        model.fit(features[train_mask], labels[train_mask])
        val_pred = model.predict(features[val_mask])
        row = {
            "rank": 0,
            "C": c_value,
            "validation_macro_f1": float(deps["f1_score"](labels[val_mask], val_pred, labels=LABEL_IDS, average="macro", zero_division=0)),
            "validation_accuracy": float(deps["accuracy_score"](labels[val_mask], val_pred)),
            "seconds": round(time.perf_counter() - started, 3),
        }
        search_rows.append(row)
        print(f"[{index}/{len(args.c_values)}] C={c_value}, val_macro_f1={row['validation_macro_f1']:.4f}")
    search_rows.sort(key=lambda item: (item["validation_macro_f1"], item["validation_accuracy"]), reverse=True)
    for rank, row in enumerate(search_rows, start=1):
        row["rank"] = rank
    write_search(search_rows, results_dir / "parameter_search.csv")
    best = search_rows[0]

    # Temperature scaling is learned on validation data. It changes confidence
    # calibration only; the class prediction remains the SVM argmax.
    temperature_model = make_pipeline(deps, float(best["C"]), seed=args.seed)
    temperature_model.fit(features[train_mask], labels[train_mask])
    validation_scores = temperature_model.decision_function(features[val_mask])
    temperature, validation_log_loss = select_temperature(
        deps,
        validation_scores,
        labels[val_mask],
    )

    train_val_mask = train_mask | val_mask
    final_model = make_pipeline(deps, float(best["C"]), seed=args.seed)
    final_model.fit(features[train_val_mask], labels[train_val_mask])
    test_pred = final_model.predict(features[test_mask])
    test_scores = final_model.decision_function(features[test_mask])
    test_prob = softmax_probabilities(test_scores, temperature)
    test_indices = np.flatnonzero(test_mask)
    overall = evaluate(deps, labels[test_mask], test_pred)

    metrics = {
        "model": "EmotionTalk emotion2vec+ base embeddings + class-weighted linear SVM",
        "embedding_model": args.embedding_model,
        "best_parameters": {"C": best["C"]},
        "probability_calibration": {
            "method": "validation temperature scaling on SVM decision scores",
            "temperature": temperature,
            "validation_log_loss": validation_log_loss,
            "note": "Temperature scaling does not change predicted class labels.",
        },
        "validation_macro_f1": best["validation_macro_f1"],
        "sample_counts": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum()),
            "final_train_plus_validation": int(train_val_mask.sum()),
        },
        "test_overall": overall,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_predictions(results_dir / "predictions.csv", data, test_indices, test_pred, test_prob)
    save_confusion_matrix(deps, labels[test_mask], test_pred, results_dir / "confusion_matrix.png")

    bundle = {
        "model": final_model,
        "label_names": LABEL_NAMES,
        "label_to_id": {name: index for index, name in enumerate(LABEL_NAMES)},
        "feature_set": "emotion2vec_plus_base_utterance_embedding",
        "embedding_model": args.embedding_model,
        "embedding_dimension": int(features.shape[1]),
        "temperature": temperature,
        "probability_method": "softmax_of_decision_scores_with_temperature",
        "best_parameters": metrics["best_parameters"],
    }
    model_path = models_dir / "emotion2vec_svm_zh.joblib"
    joblib.dump(bundle, model_path)
    print(f"Best C: {best['C']}")
    print(f"Test accuracy: {overall['accuracy']:.4f}")
    print(f"Test macro-F1: {overall['macro_f1']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved results: {results_dir}")


if __name__ == "__main__":
    main()
