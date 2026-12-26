"""Confidence-gated routing rules for the EmoRoute call simulator.

This module is deliberately independent of the emotion model and frontend. It
accepts an emotion prediction plus optional transcript text and returns a
serializable routing decision.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from backend.algorithms.semantic_risk import analyze_text


RISK_PRIORS = {
    "neutral": 0.0,
    "sad": 0.35,
    "fearful": 0.80,
    "angry": 1.00,
}

WEIGHTS = {"emotion": 0.35, "semantic": 0.35, "trend": 0.20, "waiting": 0.10}
WAIT_CAP_SECONDS = 300
ATTENTION_THRESHOLD = 0.10
PRIORITY_THRESHOLD = 0.47

ROUTE_ZH = {
    "manual_review": "人工复核",
    "attention_queue": "关注队列",
    "priority_queue": "优先队列",
    "standard_queue": "普通队列",
}


def recommend_script(route: str, urgent: bool) -> str:
    if urgent:
        return "我会立即为您联系专员，优先核实紧急情况。"
    if route == "manual_review":
        return "为了准确了解您的诉求，我会请人工客服进一步核实。"
    if route == "attention_queue":
        return "我会记录您的诉求，并跟进处理进度。"
    if route == "priority_queue":
        return "我会为您优先安排专员核实并处理。"
    return "您好，请简要描述您遇到的问题，我会协助您处理。"


def route_call(
    prediction: dict[str, Any],
    transcript: str | None = None,
    medium_threshold: float = 0.40,
    high_threshold: float = 0.50,
    *,
    trend: dict | None = None,
    wait_seconds: float = 0,
    priority_threshold: float = PRIORITY_THRESHOLD,
    apply_gate: bool = True,
) -> dict[str, Any]:
    """Fuse emotion confidence and transcript keywords into a route decision."""
    if not ATTENTION_THRESHOLD < priority_threshold <= 1:
        raise ValueError("priority threshold must exceed attention threshold and be at most 1")
    if not 0.0 < medium_threshold < high_threshold < 1.0:
        raise ValueError("Thresholds must satisfy 0 < medium < high < 1")
    emotion = str(prediction.get("emotion", ""))
    if emotion not in RISK_PRIORS:
        raise ValueError(f"Unsupported emotion: {emotion!r}")
    confidence = float(prediction.get("confidence", -1.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Prediction confidence must be between 0 and 1")

    if not isfinite(wait_seconds) or wait_seconds < 0:
        raise ValueError("wait_seconds must be finite and nonnegative")
    semantic = analyze_text(transcript)
    hits = semantic["keyword_hits"]
    text_risk = semantic["text_risk"]
    urgent = bool(hits["critical"])
    level = "low" if confidence < medium_threshold else "medium" if confidence < high_threshold else "high"
    # Missing history contributes zero. Never inflate a single model result by
    # redistributing missing weights to the remaining signals.
    use_emotion = not apply_gate or level == "high"
    probabilities = prediction.get('probabilities')
    uncertain = level != 'high'
    if probabilities:
        ranked = sorted((float(v) for v in probabilities.values()), reverse=True)
        uncertain = uncertain or ranked[0] - ranked[1] < 0.20
        if apply_gate and uncertain:
            use_emotion = False
    acoustic_risk = RISK_PRIORS[emotion] * confidence if use_emotion else 0.0
    trend_risk = 0.0
    if use_emotion and trend and trend["window_size"] >= 3:
        trend_risk = trend["score"]
        if not 0 <= trend_risk <= 1:
            raise ValueError("invalid trend score")
        if trend["state"] == "worsening":
            trend_risk = min(1.0, trend_risk + 0.15)
        elif trend["state"] in {"improving", "fluctuating"}:
            trend_risk *= 0.5
    inputs = {"emotion": acoustic_risk, "semantic": text_risk, "trend": trend_risk,
              "waiting": min(wait_seconds / WAIT_CAP_SECONDS, 1.0)}
    contributions = {key: round(weight * inputs[key], 6) for key, weight in WEIGHTS.items()}
    fused_risk = round(sum(contributions.values()), 6)
    reasons = []
    if acoustic_risk:
        reasons.append(f"{emotion} 情绪置信度 {confidence:.0%}")
    if trend_risk:
        reasons.append(f"最近{trend['window_size']}段{trend['label']}")
    if wait_seconds:
        reasons.append(f"已等待{wait_seconds:.0f}秒")
    if urgent:
        reasons.append("紧急风险：" + "、".join(hits["critical"]))
    elif text_risk:
        reasons.append("风险表达：" + "、".join(term for words in hits.values() for term in words))

    if apply_gate and level == "low":
        route = "manual_review"
        reasons.append("情绪置信度低，紧急人工复核" if urgent else "情绪置信度低，转人工复核")
    elif urgent:
        route = "priority_queue"
        reasons.append("紧急语义独立触发优先处理")
    elif apply_gate and level == "medium":
        route = "attention_queue"
        reasons.append("情绪置信度中等，提示关注")
    elif fused_risk >= priority_threshold:
        route = "priority_queue"
        reasons.append(f"融合评分 {fused_risk:.3f} 达到优先门槛")
    elif text_risk >= 0.70:
        route = "priority_queue"
        reasons.append("高置信度下语义风险达到独立升级门槛" if apply_gate else "语义风险达到独立升级门槛")
    elif fused_risk >= ATTENTION_THRESHOLD:
        route = "attention_queue"
        reasons.append(f"融合评分 {fused_risk:.3f} 达到关注门槛")
    else:
        route = "standard_queue"
        reasons.append("融合评分未达到关注门槛")

    agent = {
        "manual_review": "复核专员", "priority_queue": "高级专员",
        "attention_queue": "跟进客服", "standard_queue": "常规客服",
    }[route]
    return {
        **semantic,
        "route": route,
        "route_zh": ROUTE_ZH[route],
        "recommended_agent": agent,
        "confidence_level": level,
        "urgent": urgent,
        "routing_score": 1.0 if urgent else fused_risk,
        "fusion_score": fused_risk,
        "contributions": contributions,
        "trend_risk": round(trend_risk, 6),
        "wait_seconds": wait_seconds,
        "waiting_risk": round(inputs["waiting"], 6),
        "score_thresholds": {"attention": ATTENTION_THRESHOLD, "priority": priority_threshold},
        "acoustic_risk": round(acoustic_risk, 6),
        "low_confidence": level == "low",
        "acoustic_uncertain": uncertain,
        "reasons": reasons,
        "recommended_script": recommend_script(route, urgent),
        "thresholds": {"medium": medium_threshold, "high": high_threshold},
    }
