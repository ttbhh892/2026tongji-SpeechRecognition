"""Reproducible scenario ablation. Only the full policy applies confidence gates."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.algorithms.emotion_trend import analyze_trend
from backend.algorithms.route_call import MODEL_THRESHOLDS
from backend.algorithms.routing_engine import route_call, PRIORITY_THRESHOLD, ATTENTION_THRESHOLD, WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "A": ("仅情绪", ["emotion"]),
    "B": ("仅语义", ["semantic"]),
    "C": ("情绪 + 语义", ["emotion", "semantic"]),
    "D": ("加入趋势", ["emotion", "semantic", "trend"]),
    "D+": ("四信号无门控", list(WEIGHTS)),
    "E": ("完整门控", list(WEIGHTS)),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(row, method="E", threshold=PRIORITY_THRESHOLD, medium=.4, high=.5):
    history = [float(x) for x in row["history"].split()]
    if not all(0 <= x <= 1 for x in history):
        raise ValueError("Invalid risk history")
    r = route_call(row, row["transcript"], medium, high, trend=analyze_trend(history),
                   wait_seconds=float(row["wait_seconds"]), priority_threshold=threshold,
                   apply_gate=method == "E")
    if method in ("E", "D+"):
        return r["route"]
    # Rescale retained weights to sum to one. Excluded text must not trigger overrides.
    active = METHODS[method][1]
    score = sum(r["contributions"][k] for k in active) / sum(WEIGHTS[k] for k in active)
    if score >= threshold or ("semantic" in active and r["text_risk"] >= .70):
        return "priority_queue"
    return "attention_queue" if score >= ATTENTION_THRESHOLD else "standard_queue"


def metrics(rows, routes):
    if not rows or len(rows) != len(routes) or {r["priority"] for r in rows} != {"0", "1"}:
        raise ValueError("Expected aligned cases with both positive and negative labels")
    counts = Counter((row["priority"], route) for row, route in zip(rows, routes))
    positives = sum(r["priority"] == "1" for r in rows)
    negatives = len(rows) - positives
    tp, fp = (counts[k, "priority_queue"] for k in ("1", "0"))
    reviewed = counts["1", "manual_review"]
    reviews = reviewed + counts["0", "manual_review"]
    return dict(n=len(rows), positives=positives, negatives=negatives, tp=tp, fp=fp,
                fn=positives-tp, tn=negatives-fp, reviews=reviews, positive_reviews=reviewed,
                recall=tp/positives, false_rate=fp/negatives, review_rate=reviews/len(rows),
                precision=tp/(tp+fp) if tp+fp else None, coverage=(tp+reviewed)/positives)


def experiment(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate scenario id")
    matrix = {key: [evaluate(r, key) for r in rows] for key in METHODS}
    methods = [dict(method=k, label=METHODS[k][0], **metrics(rows, routes)) for k, routes in matrix.items()]
    details = [{**r, **{k: matrix[k][i] for k in matrix}} for i, r in enumerate(rows)]
    def sweep(**params):
        return metrics(rows, [evaluate(r, **params) for r in rows])
    thresholds = [dict(threshold=t, **sweep(threshold=t)) for t in (.30,.35,.40,.45,.47,.50,.55,.60,.65)]
    gates = [dict(medium=m, **sweep(medium=m)) for m in (.30,.35,.40,.45,.49)]
    return dict(methods=methods, thresholds=thresholds, gates=gates), details


def noise_summary(rows):
    clean = {(r["model"], r["case"]): r for r in rows if r["condition"] == "clean"}
    output = []
    for model in ("zh_svm",):
        for condition in ("speech", "clicks", "phone"):
            subset = [r for r in rows if r["model"] == model and r["condition"] == condition]
            if len(subset) != 3 or len({r["case"] for r in subset}) != 3:
                raise ValueError("Missing or duplicate noise case")
            def changes(field):
                return sum(r[field] != clean[model, r["case"]][field] for r in subset)
            output.append(dict(model=model, condition=condition, n=len(subset),
                               emotion_changes=changes("emotion"), route_changes=changes("route"),
                               transcript_changes=changes("transcript")))
    return output


def public_proxy():
    output = []
    for model, folder in [("zh_svm", "emotiontalk_svm")]:
        rows = read_csv(ROOT / "results" / folder / "predictions.csv")
        limits = MODEL_THRESHOLDS[model]
        targets, routes = [], []
        for r in rows:
            # Standalone emotion proxy, not labeled customer priority.
            targets.append({"priority": str(int(r["true_label"] in ("angry", "fearful")))})
            if float(r["confidence"]) < limits["medium"]:
                routes.append("manual_review")
            elif r["predicted_label"] in ("angry", "fearful") and float(r["confidence"]) >= limits["high"]:
                routes.append("priority_queue")
            else:
                routes.append("standard_queue")
        output.append(dict(model=model, **limits, **metrics(targets, routes)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "data/routing_scenarios.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/routing")
    args = parser.parse_args()
    report, details = experiment(read_csv(args.cases))
    report["dataset"] = args.cases.name
    report["proxy"] = public_proxy()
    noise = args.output / "noise.csv"
    if noise.exists():
        report["noise"] = noise_summary(read_csv(noise))
    args.output.mkdir(exist_ok=True, parents=True)
    for key, rows in {**report, "decisions": details}.items():
        if isinstance(rows, list):
            write_csv(args.output / f"ablation_{key}.csv", rows)
    (args.output / "ablation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf8")
    for row in report["methods"]:
        print(row["method"], row["tp"], row["fp"], row["reviews"])


if __name__ == "__main__":
    main()
