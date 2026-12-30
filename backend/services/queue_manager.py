"""Authoritative, single-process queue for the local call-centre simulator."""
import json
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic, time
from uuid import uuid4

from backend.algorithms.emotion_trend import WINDOW, analyze_trend, emotion_risk
from backend.algorithms.route_call import MODEL_THRESHOLDS
from backend.algorithms.routing_engine import route_call

ORDER = ("priority_queue", "manual_review", "attention_queue", "standard_queue")
NAMES = {"neutral": "中性", "sad": "悲伤", "angry": "愤怒", "fearful": "紧张"}


class QueueConflict(Exception):
    pass


@dataclass
class Ticket:
    id: str
    data: dict
    joined: float
    since: int
    agent: str | None = None
    accepted_wait: int | None = None

    def view(self, now):
        data = self.data
        wait = self.accepted_wait if self.agent else max(0, int(now - self.joined))
        limits = MODEL_THRESHOLDS[data["emotion_model"]]
        routing = route_call(data, data["transcript"], limits["medium"], limits["high"],
                             trend=data["trend"], wait_seconds=wait)
        return {
            "id": self.id, "call_id": data["call_id"], "source": data["source"],
            "since": self.since, "agent": self.agent, "points": data["points"],
            "status": "serving" if self.agent else "waiting",
            "result": {
                "emotion_model": data["emotion_model"], "transcript": data["transcript"],
                "emotion_prediction": {"emotion": data["emotion"], "confidence": data["confidence"],
                                       "emotion_zh": NAMES[data["emotion"]]},
                "trend": data["trend"], "routing": routing,
            },
        }


class QueueManager:
    def __init__(self, clock=monotonic, capacity=128, db=None):
        self.db = db
        self.last_route = {}
        self.clock = clock
        self.capacity = capacity
        self.lock = Lock()
        self.tickets: dict[str, Ticket] = {}
        self.closed: dict[str, str] = {}
        self.revision = 0
        if db:
            rows, self.revision = db.restore()
            now, wall = clock(), time()
            for row in rows:
                joined = now - max(0, wall - row["since"] / 1000)
                item = Ticket(row["ticket"], json.loads(row["evidence"]), joined,
                              row["since"], row["agent"], row["accepted_wait"])
                self.tickets[item.id] = item
                self.last_route[item.id] = row["last_route"]

    def _save(self, item, event, view):
        if self.db:
            self.db.save_ticket(item, event, view)
        self.last_route[item.id] = view["result"]["routing"]["route"]

    def join(self, data, *, update_id=None):
        """Duplicate submissions are idempotent. Updates retain the original wait."""
        data = {**data, "trend": analyze_trend([
            emotion_risk(p["values"]) for p in data["points"][-WINDOW:]
        ])}
        with self.lock:
            now = self.clock()
            key = data["call_id"]
            if update_id is not None:
                item = self.tickets[update_id]
                if item.agent or item.data["call_id"] != key:
                    raise QueueConflict("只能更新同一通尚未接入的电话")
                item = replace(item, data=data)
            else:
                if key in self.closed:
                    raise QueueConflict("该通话已经结束或撤回")
                for row in self.tickets.values():
                    if row.data["call_id"] == key:
                        if row.data != data:
                            raise QueueConflict("通话已入队，请更新已有记录")
                        return row.view(now)
                if self.db and self.db.used(key):
                    raise QueueConflict("该通话已处理")
                if len(self.tickets) >= self.capacity:
                    raise QueueConflict("队列已满")
                item = Ticket("ER-" + uuid4().hex[:12], data, now, int(time() * 1000))
            view = item.view(now)
            self._save(item, "updated" if update_id else "joined", view)
            self.tickets[item.id] = item
            self.revision += 1
            return view

    def accept(self, key, agent):
        with self.lock:
            item = self.tickets[key]
            if item.agent:
                raise QueueConflict("通话已被坐席接入")
            if any(row.agent == agent for row in self.tickets.values()):
                raise QueueConflict("请先结束当前接待的通话")
            now = self.clock()
            item = replace(item, accepted_wait=max(0, int(now - item.joined)), agent=agent)
            view = item.view(now)
            self._save(item, "accepted", view)
            self.tickets[key] = item
            self.revision += 1
            return view

    def remove(self, key, agent=None):
        with self.lock:
            item = self.tickets[key]
            if agent is None and item.agent:
                raise QueueConflict("接入后请由对应坐席结束通话")
            if agent is not None and agent != item.agent:
                raise QueueConflict("仅接入该通话的坐席可以结束通话")
            self._save(item, "finished" if agent else "cancelled", item.view(self.clock()))
            del self.last_route[key]
            del self.tickets[key]
            self.closed[item.data["call_id"]] = key
            if len(self.closed) > self.capacity * 4:
                del self.closed[next(iter(self.closed))]
            self.revision += 1
            return {"id": key, "status": "finished" if agent else "cancelled"}

    def snapshot(self):
        with self.lock:
            now = self.clock()
            waiting, serving = [], []
            counts = dict.fromkeys(ORDER, 0)
            for item in self.tickets.values():
                view = item.view(now)
                if item.agent:
                    serving.append(view)
                else:
                    waiting.append(view)
                    route = view["result"]["routing"]["route"]
                    if self.last_route[item.id] != route:
                        self._save(item, "rerouted", view)
                        self.revision += 1
                    counts[route] += 1
            # Stable sort retains insertion order for same-second ties.
            def order(row):
                r = row["result"]["routing"]
                return (not r["urgent"], ORDER.index(r["route"]), -r["routing_score"], -r["wait_seconds"])
            waiting.sort(key=order)
            return {"revision": self.revision, "waiting": waiting, "serving": serving, "counts": counts}
