"""SQLite history and queue checkpoints for one local EmoRoute process."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS calls (
                    id TEXT PRIMARY KEY, model TEXT NOT NULL, source TEXT NOT NULL,
                    started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL,
                    transcript TEXT, prediction TEXT
                );
                CREATE TABLE IF NOT EXISTS segments (
                    call_id TEXT NOT NULL REFERENCES calls(id), number INTEGER NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(call_id, number)
                );
                CREATE TABLE IF NOT EXISTS queue_records (
                    ticket TEXT PRIMARY KEY, call_id TEXT UNIQUE NOT NULL REFERENCES calls(id),
                    since INTEGER NOT NULL, state TEXT NOT NULL, agent TEXT,
                    accepted_wait INTEGER, evidence TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS routing_records (
                    id INTEGER PRIMARY KEY, call_id TEXT NOT NULL REFERENCES calls(id),
                    at TEXT NOT NULL, event TEXT NOT NULL, ticket TEXT, agent TEXT,
                    segment INTEGER, decision TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS route_history ON routing_records(call_id, id);
                CREATE INDEX IF NOT EXISTS call_time ON calls(started_at);
                CREATE INDEX IF NOT EXISTS queue_state ON queue_records(state);
            """)
            db.execute("UPDATE calls SET status='interrupted', ended_at=? WHERE status='active'", (utc(),))

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def start(self, key, call):
        with self.connection() as db:
            db.execute("INSERT INTO calls(id,model,source,started_at,status) VALUES(?,?,?,?,'active')",
                       (key, call.model, call.source, call.started_at))

    def end(self, key, ended_at, status="ended"):
        with self.connection() as db:
            db.execute("UPDATE calls SET ended_at=?, status=? WHERE id=? AND status='active'",
                       (ended_at, status, key))

    @staticmethod
    def record(db, key, event, routing, ticket=None, agent=None, number=None):
        db.execute("""INSERT INTO routing_records(call_id,at,event,ticket,agent,segment,decision)
                      VALUES(?,?,?,?,?,?,?)""", (key, utc(), event, ticket, agent, number, encode(routing)))

    def segment(self, key, segment):
        with self.connection() as db:
            number = segment["segment_id"]
            db.execute("INSERT INTO segments VALUES(?,?,?)", (key, number, encode(segment)))
            self.record(db, key, "segment", segment["routing"], number=number)

    def summary(self, key, result):
        prediction = dict(result["emotion_prediction"])
        prediction.pop("audio_path", None)
        with self.connection() as db:
            if not key:
                key = uuid4().hex
                now = utc()
                db.execute("""INSERT INTO calls(id,model,source,started_at,ended_at,status)
                              VALUES(?,?,'upload',?,?,'ended')""", (key, result["emotion_model"], now, now))
            updated = db.execute("UPDATE calls SET transcript=?, prediction=?, model=? WHERE id=?",
                                 (result["transcript"], encode(prediction), result["emotion_model"], key))
            if not updated.rowcount:
                raise KeyError(key)
            self.record(db, key, "analysis", result["routing"])
        return key

    def save_ticket(self, item, event, view):
        data = item.data
        key = data["call_id"]
        state = event if event in ("finished", "cancelled") else view["status"]
        with self.connection() as db:
            now = utc()
            db.execute("""INSERT OR IGNORE INTO calls(id,model,source,started_at,ended_at,status)
                          VALUES(?,?,?,?,?,'ended')""", (key, data["emotion_model"], data["source"], now, now))
            db.execute("""INSERT INTO queue_records VALUES(?,?,?,?,?,?,?)
                          ON CONFLICT(ticket) DO UPDATE SET state=excluded.state, agent=excluded.agent,
                          accepted_wait=excluded.accepted_wait, evidence=excluded.evidence""",
                       (item.id, key, item.since, state, item.agent, item.accepted_wait, encode(data)))
            self.record(db, key, event, view["result"]["routing"], item.id, item.agent)

    def restore(self):
        with self.connection() as db:
            rows = db.execute("""SELECT q.*, (SELECT json_extract(decision,'$.route') FROM routing_records
                                 WHERE call_id=q.call_id AND ticket=q.ticket ORDER BY id DESC LIMIT 1) AS last_route
                                 FROM queue_records q WHERE state IN ('waiting','serving')
                                 ORDER BY since, rowid""").fetchall()
            revision = db.execute("SELECT count(*) FROM routing_records WHERE ticket IS NOT NULL").fetchone()[0]
            return rows, revision

    def used(self, key):
        with self.connection() as db:
            return db.execute("SELECT 1 FROM queue_records WHERE call_id=?", (key,)).fetchone() is not None

    def history(self, limit, offset, query):
        where = """WHERE instr(c.id, ?) OR instr(coalesce(c.transcript,''), ?)
                   OR instr(coalesce(q.ticket,''), ?) OR instr(json_extract(q.evidence,'$.transcript'), ?)
                   OR EXISTS (SELECT 1 FROM segments s WHERE s.call_id=c.id
                              AND instr(json_extract(s.payload,'$.transcript'), ?))"""
        params = (query,) * 5
        source = " FROM calls c LEFT JOIN queue_records q ON q.call_id=c.id " + where
        with self.connection() as db:
            total = db.execute("SELECT count(*)" + source, params).fetchone()[0]
            rows = db.execute("""SELECT c.id AS call_id,c.model,c.source,c.started_at,c.ended_at,c.status,
                q.ticket,q.state AS queue_status,q.agent,
                (SELECT count(*) FROM segments WHERE call_id=c.id) AS segment_count,
                (SELECT json_extract(decision,'$.route_zh') FROM routing_records
                 WHERE call_id=c.id ORDER BY id DESC LIMIT 1) AS route""" +
                source + " ORDER BY c.started_at DESC,c.rowid DESC LIMIT ? OFFSET ?", (*params, limit, offset))
            return {"total": total, "items": [dict(row) for row in rows]}

    def detail(self, key):
        with self.connection() as db:
            row = db.execute("SELECT * FROM calls WHERE id=?", (key,)).fetchone()
            if not row:
                raise KeyError(key)
            result = dict(row)
            result["call_id"] = result.pop("id")
            result["prediction"] = json.loads(row["prediction"]) if row["prediction"] else None
            result["segments"] = [json.loads(s[0]) for s in db.execute(
                "SELECT payload FROM segments WHERE call_id=? ORDER BY number", (key,))]
            result["events"] = [dict(r, decision=json.loads(r["decision"])) for r in db.execute(
                "SELECT * FROM routing_records WHERE call_id=? ORDER BY id", (key,))]
            ticket = db.execute("SELECT * FROM queue_records WHERE call_id=?", (key,)).fetchone()
            result["queue"] = dict(ticket, evidence=json.loads(ticket["evidence"])) if ticket else None
            return result
