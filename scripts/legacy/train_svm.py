"""Train and evaluate an eGeMAPS + RBF-SVM emotion-recognition baseline.

Hyperparameters are selected on the validation split only. The final model is
refit on train+validation data and evaluated once on the held-out test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


LABEL_NAMES = ["neutral", "angry", "sad", "fearful"]
LABEL_IDS = list(range(len(LABEL_NAMES)))


def import_training_dependencies() -> dict[str, Any]:
    try:
        import joblib
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependency. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install "
            "scikit-learn joblib matplotlib"
        ) from exc
    return locals()


def parse_number_list(value: str) -> list[float]:
    numbers = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not numbers or any(number <= 0 for number in numbers):
        raise argparse.ArgumentTypeError("Expected comma-separated positive numbers")
    return numbers


def parse_gamma_list(value: str) -> list[str | float]:
    parsed: list[str | float] = []
    for item in value.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item in {"scale", "auto"}:
            parsed.append(item)
        else:
            number = float(item)
            if number <= 0:
                raise argparse.ArgumentTypeError("Numeric gamma values must be positive")
            parsed.append(number)
    if not parsed:
        raise argparse.ArgumentTypeError("At least one gamma value is required")
    return parsed


def load_features(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"X", "y", "split", "dataset", "speaker_id", "output_path", "feature_names"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Feature archive is missing arrays: {sorted(missing)}")
        data = {name: archive[name] for name in archive.files}

    x = data["X"]
    y = data["y"]
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Invalid feature shapes: X={x.shape}, y={y.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    if set(np.unique(y).tolist()) != set(LABEL_IDS):
        raise ValueError(f"Unexpected labels: {np.unique(y).tolist()}")
    for name in ("split", "dataset", "speaker_id", "output_path"):
        if data[name].shape[0] != x.shape[0]:
            raise ValueError(f"Array '{name}' is not aligned with X")
    return data


def make_pipeline(deps: dict[str, Any], c_value: float, gamma: str | float, calibrate: bool, seed: int):
    base_svm = deps["SVC"](
        C=c_value,
        gamma=gamma,
        kernel="rbf",
        class_weight="balanced",
        random_state=seed,
        decision_function_shape="ovr",
    )
    classifier = (
        deps["CalibratedClassifierCV"](base_svm, method="sigmoid", cv=5, ensemble=False)
        if calibrate
        else base_svm
    )
    return deps["Pipeline"](
        [
            ("scaler", deps["StandardScaler"]()),
            ("svm", classifier),
        ]
    )


def evaluate_subset(
    deps: dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    report = deps["classification_report"](
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = deps["confusion_matrix"](y_true, y_pred, labels=LABEL_IDS)
    return {
        "num_samples": int(y_true.shape[0]),
        "accuracy": float(deps["accuracy_score"](y_true, y_pred)),
        "macro_f1": float(deps["f1_score"](y_true, y_pred, average="macro")),
        "weighted_f1": float(deps["f1_score"](y_true, y_pred, average="weighted")),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


def write_parameter_search(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["rank", "C", "gamma", "validation_macro_f1", "validation_accuracy", "seconds"],
        )
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **row})


def write_classification_report(report: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["label", "precision", "recall", "f1_score", "support"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label in [*LABEL_NAMES, "macro avg", "weighted avg"]:
            values = report[label]
            writer.writerow(
                {
                    "label": label,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1_score": values["f1-score"],
                    "support": values["support"],
                }
            )


def write_predictions(
    path: Path,
    indices: np.ndarray,
    data: dict[str, np.ndarray],
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    fieldnames = [
        "feature_index",
        "dataset",
        "speaker_id",
        "output_path",
        "true_label_id",
        "true_label",
        "predicted_label_id",
        "predicted_label",
        "correct",
        "confidence",
        *[f"prob_{name}" for name in LABEL_NAMES],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for local_index, feature_index in enumerate(indices):
            true_id = int(data["y"][feature_index])
            predicted_id = int(predictions[local_index])
            probability_row = probabilities[local_index]
            row: dict[str, Any] = {
                "feature_index": int(feature_index),
                "dataset": str(data["dataset"][feature_index]),
                "speaker_id": str(data["speaker_id"][feature_index]),
                "output_path": str(data["output_path"][feature_index]),
                "true_label_id": true_id,
                "true_label": LABEL_NAMES[true_id],
                "predicted_label_id": predicted_id,
                "predicted_label": LABEL_NAMES[predicted_id],
                "correct": int(true_id == predicted_id),
                "confidence": float(np.max(probability_row)),
            }
            row.update({f"prob_{name}": float(probability_row[i]) for i, name in enumerate(LABEL_NAMES)})
            writer.writerow(row)


def save_confusion_matrix(
    deps: dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
) -> None:
    figure, axis = deps["plt"].subplots(figsize=(7.2, 6.2))
    deps["ConfusionMatrixDisplay"].from_predictions(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        display_labels=LABEL_NAMES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("SVM normalized confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    deps["plt"].close(figure)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=script_dir / "data" / "features" / "egemaps_features.npz",
    )
    parser.add_argument("--models-dir", type=Path, default=script_dir / "models")
    parser.add_argument("--results-dir", type=Path, default=script_dir / "results" / "svm")
    parser.add_argument("--c-values", type=parse_number_list, default=parse_number_list("0.1,1,10,100"))
    parser.add_argument(
        "--gamma-values",
        type=parse_gamma_list,
        default=parse_gamma_list("scale,0.001,0.01,0.1"),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    deps = import_training_dependencies()
    feature_path = args.features.resolve()
    models_dir = args.models_dir.resolve()
    results_dir = args.results_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_features(feature_path)
    x = data["X"].astype(np.float32, copy=False)
    y = data["y"].astype(np.int64, copy=False)
    split = data["split"].astype(str)
    dataset = data["dataset"].astype(str)

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Feature archive must contain train, val, and test samples")

    x_train, y_train = x[train_mask], y[train_mask]
    x_val, y_val = x[val_mask], y[val_mask]
    x_test, y_test = x[test_mask], y[test_mask]
    print(f"Feature matrix: {x.shape}")
    print(f"train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    search_rows: list[dict[str, Any]] = []
    combinations = [(c, gamma) for c in args.c_values for gamma in args.gamma_values]
    for index, (c_value, gamma) in enumerate(combinations, start=1):
        started = time.perf_counter()
        model = make_pipeline(deps, c_value, gamma, calibrate=False, seed=args.seed)
        model.fit(x_train, y_train)
        val_pred = model.predict(x_val)
        elapsed = time.perf_counter() - started
        row = {
            "C": c_value,
            "gamma": gamma,
            "validation_macro_f1": float(deps["f1_score"](y_val, val_pred, average="macro")),
            "validation_accuracy": float(deps["accuracy_score"](y_val, val_pred)),
            "seconds": round(elapsed, 3),
        }
        search_rows.append(row)
        print(
            f"[{index:02d}/{len(combinations)}] C={c_value}, gamma={gamma}, "
            f"val_macro_f1={row['validation_macro_f1']:.4f}",
            flush=True,
        )

    search_rows.sort(
        key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"]), reverse=True
    )
    write_parameter_search(search_rows, results_dir / "parameter_search.csv")
    best = search_rows[0]
    print(f"Best parameters: C={best['C']}, gamma={best['gamma']}")

    train_val_mask = train_mask | val_mask
    final_model = make_pipeline(
        deps,
        c_value=float(best["C"]),
        gamma=best["gamma"],
        calibrate=True,
        seed=args.seed,
    )
    final_model.fit(x[train_val_mask], y[train_val_mask])
    test_pred = final_model.predict(x_test)
    test_prob = final_model.predict_proba(x_test)

    test_indices = np.flatnonzero(test_mask)
    overall = evaluate_subset(deps, y_test, test_pred)
    per_dataset: dict[str, Any] = {}
    test_datasets = dataset[test_mask]
    for dataset_name in sorted(np.unique(test_datasets).tolist()):
        subset = test_datasets == dataset_name
        per_dataset[dataset_name] = evaluate_subset(deps, y_test[subset], test_pred[subset])

    metrics = {
        "best_parameters": {"C": best["C"], "gamma": best["gamma"]},
        "validation_macro_f1": best["validation_macro_f1"],
        "sample_counts": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum()),
            "final_train_plus_validation": int(train_val_mask.sum()),
        },
        "test_overall": overall,
        "test_by_dataset": per_dataset,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_classification_report(
        overall["classification_report"], results_dir / "classification_report.csv"
    )
    write_predictions(results_dir / "predictions.csv", test_indices, data, test_pred, test_prob)
    save_confusion_matrix(deps, y_test, test_pred, results_dir / "confusion_matrix.png")

    model_bundle = {
        "model": final_model,
        "label_names": LABEL_NAMES,
        "label_to_id": {name: index for index, name in enumerate(LABEL_NAMES)},
        "feature_names": data["feature_names"].astype(str).tolist(),
        "feature_set": "eGeMAPSv02",
        "feature_level": "Functionals",
        "best_parameters": metrics["best_parameters"],
    }
    model_path = models_dir / "svm_egemaps.joblib"
    deps["joblib"].dump(model_bundle, model_path)

    print(f"Test accuracy: {overall['accuracy']:.4f}")
    print(f"Test macro-F1: {overall['macro_f1']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved results: {results_dir}")


if __name__ == "__main__":
    main()
