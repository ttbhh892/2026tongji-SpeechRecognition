"""Confidence-gated routing rules for the EmoRoute call simulator.

This module is deliberately independent of the emotion model and frontend. It
accepts an emotion prediction plus optional transcript text and returns a
serializable routing decision.
"""

from __future__ import annotations

from typing import Any


RISK_PRIORS = {
    "neutral": 0.0,
    "sad": 0.35,
    "fearful": 0.80,
    "angry": 1.00,
}

# These are small, explainable seed dictionaries for the course demo. They can
# later be moved to a database or edited from the real frontend.
KEYWORD_GROUPS = {
    "critical": [
        "人身安全", "生命危险", "报警", "诈骗", "被盗", "泄露", "急救",
        "fraud", "stolen", "emergency", "unsafe",
    ],
    "escalation": [
        "投诉", "举报", "起诉", "监管", "曝光", "主管", "经理", "人工客服",
        "complaint", "complain", "lawsuit", "lawyer", "supervisor", "manager",
    ],
    "dissatisfaction": [
        "退款", "取消", "不满意", "太差", "一直等待", "等了很久", "没人处理",
        "解决不了", "崩溃", "焦虑", "害怕", "生气",
        "refund", "cancel", "unacceptable", "waiting", "anxious", "afraid", "angry",
    ],
}

TEXT_GROUP_SCORES = {
    "critical": 1.0,
    "escalation": 0.70,
    "dissatisfaction": 0.35,
}

ROUTE_ZH = {
    "senior_agent": "高级坐席",
    "priority_queue": "优先队列",
    "standard_queue": "普通队列",
}


def find_keyword_hits(transcript: str | None) -> dict[str, list[str]]:
    """Return matched keywords grouped by severity."""
    normalized = (transcript or "").casefold()
    return {
        group: [keyword for keyword in keywords if keyword.casefold() in normalized]
        for group, keywords in KEYWORD_GROUPS.items()
    }


def calculate_text_risk(keyword_hits: dict[str, list[str]]) -> float:
    """Calculate an explainable 0..1 risk score from keyword matches."""
    if keyword_hits["critical"]:
        return 1.0
    score = 0.0
    for group in ("escalation", "dissatisfaction"):
        if keyword_hits[group]:
            score += TEXT_GROUP_SCORES[group]
            score += min(0.10, 0.05 * (len(keyword_hits[group]) - 1))
    return min(1.0, score)


def recommend_script(emotion: str, route: str) -> str:
    if route == "senior_agent":
        return "我理解您现在非常着急，我将立即为您转接高级坐席优先处理。"
    if emotion == "angry":
        return "非常抱歉给您带来不好的体验，我会优先核实并尽快处理。"
    if emotion == "fearful":
        return "请您放心，我会陪您逐项确认情况，并优先安排处理。"
    if emotion == "sad":
        return "我理解您的感受，让我先为您梳理问题并寻找解决方案。"
    return "您好，请简要描述您遇到的问题，我会协助您处理。"


def route_call(
    prediction: dict[str, Any],
    transcript: str | None = None,
    medium_threshold: float = 0.40,
    high_threshold: float = 0.50,
) -> dict[str, Any]:
    """Fuse emotion confidence and transcript keywords into a route decision."""
    if not 0.0 < medium_threshold < high_threshold < 1.0:
        raise ValueError("Thresholds must satisfy 0 < medium < high < 1")
    emotion = str(prediction.get("emotion", ""))
    if emotion not in RISK_PRIORS:
        raise ValueError(f"Unsupported emotion: {emotion!r}")
    confidence = float(prediction.get("confidence", -1.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Prediction confidence must be between 0 and 1")

    keyword_hits = find_keyword_hits(transcript)
    text_risk = calculate_text_risk(keyword_hits)
    acoustic_risk = RISK_PRIORS[emotion] * confidence
    fused_risk = min(1.0, 0.80 * acoustic_risk + 0.20 * text_risk)
    reasons: list[str] = []

    if keyword_hits["critical"]:
        route = "senior_agent"
        reasons.append("检测到安全、诈骗或紧急类关键词")
    elif emotion in {"angry", "fearful"} and confidence >= high_threshold:
        route = "senior_agent"
        reasons.append(f"{emotion} 情绪达到高置信度门槛")
    elif emotion in {"angry", "fearful"} and confidence >= medium_threshold and text_risk >= 0.70:
        route = "senior_agent"
        reasons.append("负面情绪与升级投诉关键词同时出现")
    elif emotion in {"angry", "fearful"} and confidence >= medium_threshold:
        route = "priority_queue"
        reasons.append(f"{emotion} 情绪达到中置信度门槛")
    elif emotion == "sad" and confidence >= high_threshold:
        route = "priority_queue"
        reasons.append("悲伤情绪达到高置信度门槛")
    elif text_risk >= 0.70:
        route = "priority_queue"
        reasons.append("文本包含投诉或要求升级处理的关键词")
    else:
        route = "standard_queue"
        reasons.append("未达到优先路由条件")

    low_confidence = confidence < medium_threshold
    if low_confidence:
        reasons.append("语音情绪置信度较低，建议界面提示人工关注")

    return {
        "route": route,
        "route_zh": ROUTE_ZH[route],
        "routing_score": round(fused_risk, 6),
        "acoustic_risk": round(acoustic_risk, 6),
        "text_risk": round(text_risk, 6),
        "low_confidence": low_confidence,
        "keyword_hits": keyword_hits,
        "reasons": reasons,
        "recommended_script": recommend_script(emotion, route),
        "thresholds": {
            "medium": medium_threshold,
            "high": high_threshold,
        },
    }
