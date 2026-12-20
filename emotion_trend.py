"""Short-window emotion trend estimates, independent of routing thresholds."""
from routing_engine import RISK_PRIORS

WINDOW = 5
LABELS = {
    "insufficient": "片段不足", "stable": "平稳", "worsening": "持续恶化",
    "improving": "逐渐缓和", "fluctuating": "短暂波动", "persistent": "持续负面",
}


def emotion_risk(probabilities: dict[str, float]) -> float:
    return round(min(1.0, sum(probabilities[k] * w for k, w in RISK_PRIORS.items())), 6)


def analyze_trend(history: list[float]) -> dict:
    values = history[-WINDOW:]
    n = len(values)
    delta = round(values[-1] - values[0], 6) if n else 0.0
    # Recent observations carry more weight. A single final spike cannot
    # qualify as sustained deterioration without confirmation by another point.
    score = sum(i * v for i, v in enumerate(values, 1)) / (n * (n + 1) / 2) if n else 0.0
    state = "insufficient"
    if n >= 3:
        changes = [b - a for a, b in zip(values, values[1:])]
        if delta >= 0.15 and min(changes) >= -0.05 and values[-2] - values[0] >= 0.05:
            state = "worsening"
        elif delta <= -0.15 and max(changes) <= 0.05 and values[0] - values[-2] >= 0.05:
            state = "improving"
        elif min(values[-3:]) >= 0.65:
            state = "persistent"
        elif max(values) - min(values) >= 0.15:
            state = "fluctuating"
        else:
            state = "stable"
    return {"state": state, "label": LABELS[state], "score": round(score, 6),
            "delta": delta, "window_size": n}
