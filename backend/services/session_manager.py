"""Single-process, bounded call history. Audio bytes are never retained."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from uuid import uuid4

from backend.algorithms.routing_engine import route_call
from backend.algorithms.route_call import MODEL_THRESHOLDS
from backend.algorithms.emotion_trend import WINDOW, analyze_trend, emotion_risk


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class CallConflict(Exception):
    pass


@dataclass
class Call:
    model: str
    source: str
    started_at: str = field(default_factory=timestamp)
    touched: float = field(default_factory=monotonic)
    ended_at: str | None = None
    segments: list[dict] = field(default_factory=list)

class SessionManager:
    def __init__(self, capacity=128, ttl=1800, max_segments=300, db=None):
        self.db = db
        self.calls: dict[str, Call] = {}
        self.lock = Lock()
        self.capacity, self.ttl, self.max_segments = capacity, ttl, max_segments

    def _prune(self):
        cutoff = monotonic() - self.ttl
        for key in list(self.calls):
            if self.calls[key].touched < cutoff:
                if self.db and self.calls[key].ended_at is None:
                    self.db.end(key, timestamp(), "interrupted")
                del self.calls[key]

    def start(self, model: str, source: str) -> str:
        with self.lock:
            self._prune()
            if len(self.calls) >= self.capacity:
                ended = [k for k, c in self.calls.items() if c.ended_at]
                if not ended:
                    raise CallConflict("并发通话已满")
                del self.calls[min(ended, key=lambda k: self.calls[k].touched)]
            key = uuid4().hex
            call = Call(model, source)
            if self.db:
                self.db.start(key, call)
            self.calls[key] = call
            return key

    def _active(self, key, model, source, segment_id):
        self._prune()
        call = self.calls[key]
        if call.ended_at or call.model != model or call.source != source:
            raise CallConflict("通话已结束或模型、来源不一致")
        if len(call.segments) >= self.max_segments:
            raise CallConflict("片段数量已达上限")
        if segment_id != len(call.segments) + 1:
            raise CallConflict("片段编号重复或顺序错误")
        return call

    def validate(self, key, model, source, segment_id):
        with self.lock:
            self._active(key, model, source, segment_id)

    def append(self, key, model, source, segment_id, result, end_sec=None, wait_seconds=0):
        with self.lock:
            call = self._active(key, model, source, segment_id)
            prediction = result["emotion_prediction"]
            duration = prediction["duration_sec"]
            previous = call.segments[-1]["end_sec"] if call.segments else 0
            end = round(previous + duration if end_sec is None else end_sec, 4)
            start = round(end - duration, 4)
            if start < previous - 0.0001:
                raise CallConflict("片段时间重叠")
            risk = emotion_risk(prediction["probabilities"])
            trend = analyze_trend([s["risk"] for s in call.segments[-(WINDOW-1):]] + [risk])
            limits = result.get("routing", {}).get("thresholds", MODEL_THRESHOLDS[model])
            routing = route_call(prediction, result["transcript"], limits["medium"], limits["high"],
                                 trend=trend, wait_seconds=wait_seconds)
            segment = {
                "routing": routing,
                "segment_id": segment_id, "start_sec": max(previous, start), "end_sec": end,
                "transcript": result["transcript"], "emotion": prediction["emotion"],
                "confidence": prediction["confidence"], "probabilities": prediction["probabilities"],
                "risk": risk, "trend": trend,
            }
            if self.db:
                self.db.segment(key, segment)
            call.segments.append(segment)
            call.touched = monotonic()
            return {**result, "routing": routing, "call_id": key, "segment_id": segment_id, "end_sec": end,
                    "trend": trend, "emotion_risk": risk}

    def snapshot(self, key, finish=False):
        with self.lock:
            self._prune()
            call = self.calls[key]
            if finish and call.ended_at is None:
                ended_at = timestamp()
                if self.db:
                    self.db.end(key, ended_at)
                call.ended_at = ended_at
                call.touched = monotonic()
            return {
                "call_id": key, "model": call.model, "source": call.source,
                "status": "ended" if call.ended_at else "active",
                "started_at": call.started_at, "ended_at": call.ended_at,
                "segments": list(call.segments),
                "trend": call.segments[-1]["trend"] if call.segments else analyze_trend([]),
            }
