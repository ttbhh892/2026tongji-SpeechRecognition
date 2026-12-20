"""Analyze how emotion-confidence thresholds affect call escalation decisions.

The experiment treats true angry/fearful calls as calls that should be
escalated. It is an offline sensitivity analysis over held-out predictions,
not a procedure for tuning a model on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


RISK_EMOTIONS = {"angry", "fearful"}


def parse_thresholds(value: str) -> list[float]:
    values = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not values or any(not 0.0 < threshold < 1.0 for threshold in values):
        raise argparse.ArgumentTypeError("Thresholds must be comma-separated values between 0 and 1")
    return values


def read_predictions(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"true_label", "predicted_label", "confidence"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns: {sorted(required)}")
    return rows


def safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_threshold(rows: list[dict[str, str]], threshold: float) -> dict[str, Any]:
    true_risk = [row["true_label"] in RISK_EMOTIONS for row in rows]
    routed = [
        row["predicted_label"] in RISK_EMOTIONS and float(row["confidence"]) >= threshold
        for row in rows
    ]
    tp = sum(actual and decision for actual, decision in zip(true_risk, routed))
    fp = sum(not actual and decision for actual, decision in zip(true_risk, routed))
    fn = sum(actual and not decision for actual, decision in zip(true_risk, routed))
    tn = sum(not actual and not decision for actual, decision in zip(true_risk, routed))
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    return {
        "threshold": threshold,
        "num_samples": len(rows),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "route_rate": safe_ratio(tp + fp, len(rows)),
        "miss_rate": safe_ratio(fn, tp + fn),
        "false_route_rate": safe_ratio(fp, fp + tn),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install matplotlib"
        ) from exc

    models = sorted({str(row["model"]) for row in rows})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for model in models:
        subset = [row for row in rows if row["model"] == model]
        thresholds = [row["threshold"] for row in subset]
        axes[0].plot(thresholds, [row["precision"] for row in subset], marker="o", label=f"{model} precision")
        axes[0].plot(thresholds, [row["recall"] for row in subset], marker="s", linestyle="--", label=f"{model} recall")
        axes[1].plot(thresholds, [row["miss_rate"] for row in subset], marker="o", label=f"{model} missed escalation")
        axes[1].plot(thresholds, [row["false_route_rate"] for row in subset], marker="s", linestyle="--", label=f"{model} false escalation")

    axes[0].set(title="Escalation precision-recall trade-off", xlabel="Confidence threshold", ylabel="Rate", ylim=(0.0, 1.02))
    axes[1].set(title="Routing error trade-off", xlabel="Confidence threshold", ylabel="Rate", ylim=(0.0, 1.02))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zh-predictions",
        type=Path,
        default=script_dir / "results" / "emotiontalk_svm" / "predictions.csv",
    )
    parser.add_argument(
        "--svm-predictions",
        type=Path,
        default=script_dir / "results" / "svm" / "predictions.csv",
    )
    parser.add_argument(
        "--cnn-predictions",
        type=Path,
        default=script_dir / "results" / "cnn" / "predictions.csv",
    )
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default=parse_thresholds("0.40,0.50,0.60,0.70,0.80,0.90"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=script_dir / "results" / "routing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_files = {
        "zh_svm": args.zh_predictions.resolve(),
        "svm": args.svm_predictions.resolve(),
        "cnn": args.cnn_predictions.resolve(),
    }
    missing = [f"{model}: {path}" for model, path in prediction_files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing prediction files:\n  " + "\n  ".join(missing))

    output_rows: list[dict[str, Any]] = []
    model_summaries: dict[str, Any] = {}
    for model_name, path in prediction_files.items():
        predictions = read_predictions(path)
        model_rows = []
        for threshold in args.thresholds:
            result = evaluate_threshold(predictions, threshold)
            row = {"model": model_name, **result}
            output_rows.append(row)
            model_rows.append(result)
        model_summaries[model_name] = {
            "prediction_file": path.as_posix(),
            "num_samples": len(predictions),
            "threshold_results": model_rows,
        }

    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_rows, results_dir / "threshold_sensitivity.csv")
    save_plot(output_rows, results_dir / "threshold_sensitivity.png")
    summary = {
        "task_definition": "true angry/fearful calls should be escalated",
        "warning": "This is test-set sensitivity analysis; do not claim the best test threshold as validation-tuned.",
        "models": model_summaries,
    }
    (results_dir / "threshold_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved CSV: {results_dir / 'threshold_sensitivity.csv'}")
    print(f"Saved plot: {results_dir / 'threshold_sensitivity.png'}")
    for row in output_rows:
        print(
            f"{row['model']:>3} threshold={row['threshold']:.2f} | "
            f"precision={row['precision']:.3f}, recall={row['recall']:.3f}, "
            f"miss={row['miss_rate']:.3f}, false_route={row['false_route_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
