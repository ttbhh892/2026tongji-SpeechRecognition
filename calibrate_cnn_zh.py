"""Fit calibration on validation groups; explicitly evaluate test only on request."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit

from cnn_calibration import calibrate_probabilities
from emotion_cnn import LABEL_NAMES, TemporalEmotionCNN, load_checkpoint
from train_cnn import (EmotionDataset, make_loader, run_epoch, read_metadata,
                       import_evaluation_dependencies, build_metrics,
                       write_predictions, save_confusion_matrix)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=root / 'models/cnn_zh_v2_inverse/cnn_logmel_zh.pt')
    parser.add_argument('--output-dir', type=Path, default=root / 'results/emotiontalk_cnn_calibrated')
    parser.add_argument('--metadata', type=Path, default=root / 'data/emotiontalk_processed/metadata.csv')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--evaluate-test', action='store_true', help='Evaluate --model on test; do not fit calibration')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.model, device)
    if checkpoint['label_names'] != LABEL_NAMES:
        raise ValueError('Unexpected label order')
    if checkpoint.get('calibration') and not args.evaluate_test:
        raise ValueError('Fit from the original uncalibrated model')
    rows = read_metadata(args.metadata)
    split = 'test' if args.evaluate_test else 'val'
    selected = [r for r in rows if r['split'] == split]
    if not selected:
        raise ValueError('Empty evaluation split')
    data = EmotionDataset(selected, args.metadata.resolve().parent.parent,
                          checkpoint['seconds'], checkpoint['n_mels'], False)
    loader = make_loader(data, 8, 0, False, device)
    model = TemporalEmotionCNN(checkpoint['n_mels'], 4, checkpoint['dropout']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    deps = import_evaluation_dependencies()
    outcome = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), device, deps)
    p, y = outcome['probabilities'], outcome['labels']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_test:
        adjusted = calibrate_probabilities(p, checkpoint.get('calibration'))
        outcome.update(probabilities=adjusted, predictions=adjusted.argmax(1))
        metrics = build_metrics(outcome, selected, deps)
        metrics.update(model='Chinese CNN with probability calibration',
                       calibration=checkpoint.get('calibration'),
                       uncalibrated_log_loss=float(log_loss(y, p, labels=range(4))),
                       calibrated_log_loss=float(log_loss(y, adjusted, labels=range(4))))
        (args.output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        write_predictions(args.output_dir / 'predictions.csv', selected, outcome)
        save_confusion_matrix(outcome, args.output_dir, deps)
        print(json.dumps(metrics['test_overall'], indent=2))
        return

    groups = np.array([r['group_id'] for r in selected])
    fit, check = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42).split(p, y, groups))
    if set(y[fit]) != set(range(4)) or set(y[check]) != set(range(4)):
        raise ValueError('Calibration fit and check groups must both contain all four classes')
    def parameters(x):
        bias = x[1:] - x[1:].mean()
        return dict(temperature=float(np.exp(x[0])), bias=bias.tolist(),
                    method='post_aggregation_temperature_and_bias')
    def objective(x):
        adjusted = calibrate_probabilities(p[fit], parameters(x))
        return log_loss(y[fit], adjusted, labels=range(4)) + 0.01 * np.mean(x[1:] ** 2)
    result = minimize(objective, np.zeros(5), method='L-BFGS-B', bounds=[(-2.3, 2.3)] + [(-3., 3.)] * 4)
    if not result.success:
        raise RuntimeError(f'Calibration optimizer failed: {result.message}')
    candidate = parameters(result.x)
    before = float(log_loss(y[check], p[check], labels=range(4)))
    after = float(log_loss(y[check], calibrate_probabilities(p[check], candidate), labels=range(4)))
    accepted = after < before
    checkpoint['calibration'] = candidate if accepted else None
    report = dict(accepted=accepted, check_log_loss_before=before, check_log_loss_after=after,
                  candidate=candidate, fit_groups=sorted(set(groups[fit])),
                  check_groups=sorted(set(groups[check])), source_model=str(args.model.resolve()),
                  note='Validation was previously used for model selection. Group holdout checks calibration only; test remains untouched.')
    destination = args.output_dir / 'cnn_logmel_zh_calibrated.pt'
    if destination.resolve() == args.model.resolve():
        raise ValueError('Output must not overwrite source model')
    torch.save(checkpoint, destination)
    (args.output_dir / 'calibration_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Saved: {destination}')


if __name__ == '__main__':
    main()
