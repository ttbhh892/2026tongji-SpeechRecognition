"""Train and evaluate a lightweight log-Mel + 1D-CNN emotion classifier."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from emotion_cnn import (
    LABEL_NAMES,
    TARGET_SR,
    LogMelExtractor,
    TemporalEmotionCNN,
    apply_spec_augment,
    augment_waveform,
    fix_audio_length,
    load_audio,
    load_checkpoint,
    split_audio_chunks,
)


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
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing evaluation dependency. Install with:\n"
            "  ..\\.venv\\Scripts\\python.exe -m pip install scikit-learn matplotlib"
        ) from exc
    return locals()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_metadata(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Metadata not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset", "output_path", "speaker_id", "emotion", "label", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Metadata must contain columns: {sorted(required)}")
    return rows


class EmotionDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_root: Path,
        seconds: float,
        n_mels: int,
        training: bool,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.target_length = int(round(seconds * TARGET_SR))
        self.training = training
        self.extractor = LogMelExtractor(n_mels=n_mels)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        audio_path = self.data_root / Path(row["output_path"])
        signal = load_audio(audio_path)
        if self.training:
            signal = fix_audio_length(signal, self.target_length, training=True)
            signal = augment_waveform(signal)
            chunks = [signal]
        else:
            # Identical windows and probability averaging to deployed inference.
            chunks = split_audio_chunks(signal, self.target_length, overlap=0.5)
        with torch.no_grad():
            features = self.extractor(torch.from_numpy(np.stack(chunks)))
        if self.training:
            features = apply_spec_augment(features)
        return features, int(row["label"]), index


def collate_recordings(batch):
    features, labels, indices = zip(*batch)
    return (torch.cat(features), torch.tensor(labels), torch.tensor(indices),
            [len(item) for item in features])


def make_loader(
    dataset: EmotionDataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        collate_fn=collate_recordings,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    deps: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[np.ndarray] = []
    all_indices: list[int] = []

    for features, labels, indices, chunk_counts in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if training:
                logits = model(features)
                probabilities = torch.softmax(logits, dim=1)
                loss = criterion(logits, labels)
            else:
                chunk_probabilities = torch.cat([
                    torch.softmax(model(part), dim=1)
                    for part in features.split(64)
                ])
                probabilities = torch.stack([
                    part.mean(dim=0) for part in chunk_probabilities.split(chunk_counts)
                ])
                loss = nn.functional.nll_loss(probabilities.clamp_min(1e-8).log(), labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        probabilities = probabilities.detach()
        predictions = probabilities.argmax(dim=1)
        total_loss += float(loss.item()) * labels.shape[0]
        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())
        all_probabilities.extend(probabilities.cpu().numpy())
        all_indices.extend(indices.tolist())

    labels_array = np.asarray(all_labels, dtype=np.int64)
    predictions_array = np.asarray(all_predictions, dtype=np.int64)
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(deps["accuracy_score"](labels_array, predictions_array)),
        "macro_f1": float(deps["f1_score"](labels_array, predictions_array, labels=list(range(4)), average="macro", zero_division=0)),
        "labels": labels_array,
        "predictions": predictions_array,
        "probabilities": np.asarray(all_probabilities, dtype=np.float32),
        "indices": np.asarray(all_indices, dtype=np.int64),
    }


def save_history(history: list[dict[str, Any]], results_dir: Path, deps: dict[str, Any]) -> None:
    path = results_dir / "training_history.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    figure, axes = deps["plt"].subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_macro_f1"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="validation")
    axes[1].set(title="Macro-F1", xlabel="Epoch", ylim=(0.0, 1.0))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(results_dir / "training_curves.png", dpi=180)
    deps["plt"].close(figure)


def write_predictions(
    path: Path,
    test_rows: list[dict[str, str]],
    outcome: dict[str, Any],
) -> None:
    fieldnames = [
        "dataset", "speaker_id", "output_path", "true_label_id", "true_label",
        "predicted_label_id", "predicted_label", "correct", "confidence",
        *[f"prob_{name}" for name in LABEL_NAMES],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for position, row_index in enumerate(outcome["indices"]):
            source = test_rows[int(row_index)]
            true_id = int(outcome["labels"][position])
            predicted_id = int(outcome["predictions"][position])
            probabilities = outcome["probabilities"][position]
            record: dict[str, Any] = {
                "dataset": source["dataset"],
                "speaker_id": source["speaker_id"],
                "output_path": source["output_path"],
                "true_label_id": true_id,
                "true_label": LABEL_NAMES[true_id],
                "predicted_label_id": predicted_id,
                "predicted_label": LABEL_NAMES[predicted_id],
                "correct": int(true_id == predicted_id),
                "confidence": float(probabilities[predicted_id]),
            }
            record.update({f"prob_{name}": float(probabilities[i]) for i, name in enumerate(LABEL_NAMES)})
            writer.writerow(record)


def build_metrics(outcome: dict[str, Any], test_rows: list[dict[str, str]], deps: dict[str, Any]) -> dict[str, Any]:
    labels = outcome["labels"]
    predictions = outcome["predictions"]

    def evaluate(mask: np.ndarray) -> dict[str, Any]:
        truth = labels[mask]
        predicted = predictions[mask]
        return {
            "num_samples": int(mask.sum()),
            "accuracy": float(deps["accuracy_score"](truth, predicted)),
            "macro_f1": float(
                deps["f1_score"](
                    truth,
                    predicted,
                    labels=list(range(len(LABEL_NAMES))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                deps["f1_score"](
                    truth,
                    predicted,
                    labels=list(range(len(LABEL_NAMES))),
                    average="weighted",
                    zero_division=0,
                )
            ),
            "classification_report": deps["classification_report"](
                truth,
                predicted,
                labels=list(range(len(LABEL_NAMES))),
                target_names=LABEL_NAMES,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": deps["confusion_matrix"](
                truth, predicted, labels=list(range(len(LABEL_NAMES)))
            ).tolist(),
        }

    overall_mask = np.ones(len(labels), dtype=bool)
    datasets = np.asarray([test_rows[int(index)]["dataset"] for index in outcome["indices"]])
    by_dataset = {
        name: evaluate(datasets == name)
        for name in sorted(np.unique(datasets).tolist())
    }
    return {"test_overall": evaluate(overall_mask), "test_by_dataset": by_dataset}


def save_confusion_matrix(outcome: dict[str, Any], results_dir: Path, deps: dict[str, Any]) -> None:
    figure, axis = deps["plt"].subplots(figsize=(7.2, 6.2))
    deps["ConfusionMatrixDisplay"].from_predictions(
        outcome["labels"],
        outcome["predictions"],
        labels=list(range(len(LABEL_NAMES))),
        display_labels=LABEL_NAMES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("Log-Mel 1D-CNN normalized confusion matrix")
    figure.tight_layout()
    figure.savefig(results_dir / "confusion_matrix.png", dpi=180)
    deps["plt"].close(figure)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=script_dir / "data" / "processed" / "metadata.csv")
    parser.add_argument("--models-dir", type=Path, default=script_dir / "models")
    parser.add_argument("--checkpoint-name", default="cnn_logmel.pt")
    parser.add_argument("--class-weight-power", type=float, default=1.0,
                        help="0=uniform, 0.5=square-root inverse frequency, 1=inverse frequency")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--skip-test", action="store_true", help="Only select on validation data")
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate an existing checkpoint without training")
    parser.add_argument("--results-dir", type=Path, default=script_dir / "results" / "cnn")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=0, help="Use 0 first on Windows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    args = args if args is not None else parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size, and patience must be positive")
    if args.seconds < 0.5 or args.n_mels < 16:
        raise ValueError("seconds must be >= 0.5 and n-mels must be >= 16")
    if not 0 <= args.class_weight_power <= 1 or not 0 <= args.label_smoothing < 1:
        raise ValueError("class-weight-power must be in [0,1], label-smoothing in [0,1)")
    if args.evaluate_only and args.skip_test:
        raise ValueError("evaluate-only and skip-test cannot be combined")
    if args.evaluate_only:
        saved = load_checkpoint(args.models_dir.resolve() / args.checkpoint_name, torch.device('cpu'))
        for name in ('seconds', 'n_mels', 'dropout'):
            setattr(args, name, saved[name])

    seed_everything(args.seed)
    deps = import_evaluation_dependencies()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    selected_device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if selected_device == "auto":
        selected_device = "cpu"
    device = torch.device(selected_device)

    metadata_path = args.metadata.resolve()
    data_root = metadata_path.parent.parent
    rows = read_metadata(metadata_path)
    for row in rows:
        label = int(row["label"])
        if label not in range(len(LABEL_NAMES)) or row["emotion"] != LABEL_NAMES[label]:
            raise ValueError("Metadata emotion/label mapping does not match CNN labels")
    if all(row.get("group_id") for row in rows):
        groups = {name: {r["group_id"] for r in rows if r["split"] == name}
                  for name in ("train", "val", "test")}
        if any(groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("Conversation groups overlap between splits")
    rows_by_split = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    if any(not rows_by_split[name] for name in rows_by_split):
        raise ValueError("Metadata must contain non-empty train, val, and test splits")

    models_dir = args.models_dir.resolve()
    results_dir = args.results_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    if Path(args.checkpoint_name).name != args.checkpoint_name:
        raise ValueError("checkpoint-name must be a filename")
    model_path = models_dir / args.checkpoint_name

    datasets = {
        name: EmotionDataset(
            split_rows,
            data_root=data_root,
            seconds=args.seconds,
            n_mels=args.n_mels,
            training=name == "train",
        )
        for name, split_rows in rows_by_split.items()
    }
    loaders = {
        name: make_loader(
            dataset,
            batch_size=args.batch_size,
            workers=args.workers,
            shuffle=name == "train",
            device=device,
        )
        for name, dataset in datasets.items()
    }

    train_counts = Counter(int(row["label"]) for row in rows_by_split["train"])
    if any(train_counts[i] == 0 for i in range(len(LABEL_NAMES))):
        raise ValueError("Training split must contain all four classes")
    class_weights = torch.tensor(
        [(len(rows_by_split["train"]) / (len(LABEL_NAMES) * train_counts[i])) ** args.class_weight_power for i in range(len(LABEL_NAMES))],
        dtype=torch.float32,
        device=device,
    )
    model = TemporalEmotionCNN(args.n_mels, len(LABEL_NAMES), args.dropout).to(device)
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}")
    print(f"Samples: train={len(datasets['train'])}, val={len(datasets['val'])}, test={len(datasets['test'])}")
    print(f"Trainable parameters: {parameter_count:,}")
    print(f"Class weights: {class_weights.cpu().tolist()}")

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, 1 if args.evaluate_only else args.epochs + 1):
        train_outcome = run_epoch(model, loaders["train"], criterion, device, deps, optimizer)
        val_outcome = run_epoch(model, loaders["val"], criterion, device, deps)
        scheduler.step(val_outcome["macro_f1"])
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_outcome["loss"],
            "train_accuracy": train_outcome["accuracy"],
            "train_macro_f1": train_outcome["macro_f1"],
            "val_loss": val_outcome["loss"],
            "val_accuracy": val_outcome["accuracy"],
            "val_macro_f1": val_outcome["macro_f1"],
        }
        for label_id, name in enumerate(LABEL_NAMES):
            actual = val_outcome['labels'] == label_id
            predicted = val_outcome['predictions'] == label_id
            row[f'val_{name}_recall'] = float((actual & predicted).sum() / max(1, actual.sum()))
            row[f'val_{name}_predicted_count'] = int(predicted.sum())
        print('Validation ' + ' | '.join(
            f"{name}: recall={row[f'val_{name}_recall']:.3f}, predicted={row[f'val_{name}_predicted_count']}"
            for name in LABEL_NAMES), flush=True)
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={row['train_loss']:.4f}, F1={row['train_macro_f1']:.4f} | "
            f"val loss={row['val_loss']:.4f}, F1={row['val_macro_f1']:.4f}",
            flush=True,
        )

        if val_outcome["macro_f1"] > best_f1 + 1e-4:
            best_f1 = val_outcome["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_id": "zh_cnn" if args.checkpoint_name == "cnn_logmel_zh.pt" else "cnn",
                    "training_metadata": str(metadata_path),
                    "label_names": LABEL_NAMES,
                    "sample_rate": TARGET_SR,
                    "n_mels": args.n_mels,
                    "seconds": args.seconds,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "validation_macro_f1": best_f1,
                    "class_weight_power": args.class_weight_power,
                    "label_smoothing": args.label_smoothing,
                    "evaluation_protocol": "50_percent_overlap_mean_probabilities",
                },
                model_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {epoch} epochs")
                break

    if history:
        save_history(history, results_dir, deps)
        (results_dir / 'validation_summary.json').write_text(json.dumps({
            'best_epoch': best_epoch, 'validation_macro_f1': best_f1,
            'class_weight_power': args.class_weight_power,
            'checkpoint': str(model_path),
        }, indent=2), encoding='utf-8')
    if args.skip_test:
        print(f"Validation macro-F1: {best_f1:.4f}; test set not evaluated. Model: {model_path}")
        return
    checkpoint = load_checkpoint(model_path, device)
    model.load_state_dict(checkpoint["state_dict"])
    best_epoch = int(checkpoint['best_epoch'])
    best_f1 = float(checkpoint['validation_macro_f1'])
    test_outcome = run_epoch(model, loaders["test"], criterion, device, deps)
    metrics = build_metrics(test_outcome, rows_by_split["test"], deps)
    metrics.update(
        {
            "model": "log-Mel + lightweight 1D-CNN",
            "best_epoch": best_epoch,
            "validation_macro_f1": best_f1,
            "training_seconds": round(time.perf_counter() - started, 3),
            "trainable_parameters": parameter_count,
            "configuration": {
                "sample_rate": TARGET_SR,
                "seconds": args.seconds,
                "n_mels": args.n_mels,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "seed": args.seed,
                "class_weight_power": checkpoint.get('class_weight_power', 1.0),
                "label_smoothing": checkpoint.get('label_smoothing', 0.05),
                "evaluation_protocol": "50_percent_overlap_mean_probabilities",
            },
        }
    )
    (results_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_predictions(results_dir / "predictions.csv", rows_by_split["test"], test_outcome)
    save_confusion_matrix(test_outcome, results_dir, deps)

    overall = metrics["test_overall"]
    print(f"Best validation macro-F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"Test accuracy: {overall['accuracy']:.4f}")
    print(f"Test macro-F1: {overall['macro_f1']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved results: {results_dir}")


if __name__ == "__main__":
    main()
