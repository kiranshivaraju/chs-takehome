"""SQLite: the message queue, case files, tickets for the dispatcher board, the outbox, and an audit log.

In production the queue would be a managed broker and the rest a real database; the shape stays the same.
"""
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager

from common.config import RUNS

DB_PATH = os.environ.get("CHS_DB", str(RUNS / "chs.sqlite"))
_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS inbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT, msg_id TEXT UNIQUE, phone TEXT, kind TEXT, text TEXT, file TEXT,
  received_at REAL, state TEXT DEFAULT 'queued', attempts INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS cases (phone TEXT PRIMARY KEY, data TEXT, updated_at REAL);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY, phone TEXT, data TEXT, board TEXT, priority TEXT, created_at REAL, updated_at REAL,
  claimed_by TEXT, callback_done INTEGER DEFAULT 0, visit TEXT, customer_replied INTEGER DEFAULT 0, draft TEXT);
CREATE TABLE IF NOT EXISTS outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT, phone TEXT, text TEXT, text_en TEXT, source TEXT, kind TEXT,
  ticket_id TEXT, sent_at REAL);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, actor TEXT, action TEXT, detail TEXT, at REAL);
"""
FIRST_TICKET_NUMBER = 26001
BOARD_FOR_STATUS = {"needs_info": "waiting", "pending_dispatcher_review": "to_check", "escalated_to_human_now": "to_check"}
DISPATCHER_OWNED = {"in_review", "approved", "closed"}


def connect(path: str | None = None) -> sqlite3.Connection:
    """Open (or switch to) a database. Tests and the scenario runner pass their own path."""
    global _conn, DB_PATH
    with _lock:
        if path:
            DB_PATH = path
        os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
        _conn.row_factory = sqlite3.Row
        _conn.executescript(SCHEMA)
        cols = {r["name"] for r in _conn.execute("PRAGMA table_info(tickets)")}
        if "draft" not in cols:  # databases created before the draft column existed
            _conn.execute("ALTER TABLE tickets ADD COLUMN draft TEXT")
        # messages a previous run was processing when it stopped: put them back in the queue
        _conn.execute("UPDATE inbox SET state='queued' WHERE state='processing'")
        return _conn


@contextmanager
def db():
    with _lock:
        conn = _conn or connect()
        yield conn


def reset() -> None:
    with db() as c:
        for t in ("inbox", "cases", "tickets", "outbox", "audit"):
            c.execute(f"DELETE FROM {t}")


# ---------- inbox (the queue) ----------

def enqueue(msg_id: str, phone: str, kind: str, text: str | None = None, file: str | None = None,
            at: float | None = None, state: str = "queued") -> bool:
    """Idempotent on msg_id: WhatsApp can deliver the same message twice. Returns False for a duplicate."""
    with db() as c:
        cur = c.execute("INSERT OR IGNORE INTO inbox (msg_id, phone, kind, text, file, received_at, state) VALUES (?,?,?,?,?,?,?)",
                        (msg_id, phone, kind, text, file, at or time.time(), state))
        return cur.rowcount == 1


def ready_batches(quiet: float, cap: float, now: float | None = None) -> dict[str, list[dict]]:
    """Queued messages per phone whose sender has gone quiet for `quiet` s, or whose first message is `cap` s old."""
    now = now or time.time()
    with db() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM inbox WHERE state='queued' ORDER BY id")]
    by_phone: dict[str, list[dict]] = {}
    for r in rows:
        by_phone.setdefault(r["phone"], []).append(r)
    return {p: msgs for p, msgs in by_phone.items()
            if now - msgs[-1]["received_at"] >= quiet or now - msgs[0]["received_at"] >= cap}


def requeue_or_fail(msgs: list[dict], max_attempts: int) -> None:
    """After a bug, retry each message on its own count, so one bad message does not fail the good ones."""
    with db() as c:
        for m in msgs:
            c.execute("UPDATE inbox SET state=?, attempts=attempts+1 WHERE id=?",
                      ("queued" if m["attempts"] + 1 < max_attempts else "failed", m["id"]))


def replied_since(phone: str, since: float) -> bool:
    with db() as c:
        return c.execute("SELECT 1 FROM outbox WHERE phone=? AND sent_at>=?", (phone, since)).fetchone() is not None


def mark(ids: list[int], state: str) -> None:
    with db() as c:
        c.executemany("UPDATE inbox SET state=? WHERE id=?", [(state, i) for i in ids])


# ---------- cases ----------

def load_case(phone: str) -> dict | None:
    with db() as c:
        row = c.execute("SELECT data FROM cases WHERE phone=?", (phone,)).fetchone()
    return json.loads(row["data"]) if row else None


def save_case(phone: str, data: dict) -> None:
    with db() as c:
        c.execute("INSERT INTO cases (phone, data, updated_at) VALUES (?,?,?) "
                  "ON CONFLICT(phone) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
                  (phone, json.dumps(data, ensure_ascii=False), time.time()))


def drop_case(phone: str) -> None:
    with db() as c:
        c.execute("DELETE FROM cases WHERE phone=?", (phone,))


# ---------- tickets ----------

def new_ticket_id() -> str:
    """Reserves the number by inserting a placeholder row, so two callers can never get the same id."""
    with db() as c:
        n = c.execute("SELECT MAX(CAST(SUBSTR(ticket_id, 5) AS INTEGER)) FROM tickets").fetchone()[0]
        tid = f"TCK-{max(n or 0, FIRST_TICKET_NUMBER - 1) + 1}"
        c.execute("INSERT INTO tickets (ticket_id, board, priority, created_at, updated_at) VALUES (?, 'new', 'P3', ?, ?)",
                  (tid, time.time(), time.time()))
    return tid


def upsert_ticket(ticket_id: str, phone: str, ticket: dict, customer_update: bool = False) -> None:
    """The agent writes the ticket. It moves the card only while the dispatcher has not taken it."""
    now = time.time()
    with db() as c:
        row = c.execute("SELECT board, priority FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if row is None or row["board"] == "new":
            c.execute("INSERT OR REPLACE INTO tickets (ticket_id, phone, data, board, priority, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                      (ticket_id, phone, json.dumps(ticket, ensure_ascii=False), BOARD_FOR_STATUS[ticket["status"]],
                       ticket["urgency_suggested"], now, now))
            return
        board = row["board"] if row["board"] in DISPATCHER_OWNED else BOARD_FOR_STATUS[ticket["status"]]
        set_by_person = c.execute("SELECT 1 FROM audit WHERE ticket_id=? AND action='set_priority'", (ticket_id,)).fetchone()
        priority = row["priority"] if set_by_person else ticket["urgency_suggested"]  # a dispatcher's choice sticks
        c.execute("UPDATE tickets SET data=?, board=?, priority=?, updated_at=?, customer_replied=customer_replied OR ? "
                  "WHERE ticket_id=?",
                  (json.dumps(ticket, ensure_ascii=False), board, priority, now,
                   int(customer_update and row["board"] in DISPATCHER_OWNED | {"to_check"}), ticket_id))


def get_ticket(ticket_id: str) -> dict | None:
    with db() as c:
        row = c.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    return _ticket_row(row) if row else None


def list_tickets() -> list[dict]:
    with db() as c:
        return [_ticket_row(r) for r in c.execute("SELECT * FROM tickets WHERE board != 'new' ORDER BY priority, created_at")]


def _ticket_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["ticket"] = json.loads(d.pop("data") or "{}")
    d["visit"] = json.loads(d["visit"]) if d["visit"] else None
    d["draft"] = json.loads(d["draft"]) if d["draft"] else None
    return d


def update_ticket_fields(ticket_id: str, **fields) -> None:
    for key in ("visit", "draft"):
        if fields.get(key) is not None:
            fields[key] = json.dumps(fields[key], ensure_ascii=False)
    if "ticket" in fields:
        fields["data"] = json.dumps(fields.pop("ticket"), ensure_ascii=False)
    cols = ", ".join(f"{k}=?" for k in fields)
    with db() as c:
        c.execute(f"UPDATE tickets SET {cols}, updated_at=? WHERE ticket_id=?", (*fields.values(), time.time(), ticket_id))


def transition(ticket_id: str, allowed_from: set[str], **fields) -> bool:
    """Atomic check-and-move for dispatcher actions: two dispatchers clicking at once cannot both win."""
    with db() as c:
        row = c.execute("SELECT board FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if not row or row["board"] not in allowed_from:
            return False
        update_ticket_fields(ticket_id, **fields)
        return True


def stale_waiting(minutes: float, now: float | None = None) -> list[str]:
    """Phones whose ticket is still waiting on the customer after `minutes` of silence."""
    now = now or time.time()
    out = []
    with db() as c:
        for r in c.execute("SELECT phone, data FROM cases"):
            d = json.loads(r["data"])
            if d.get("ticket_id") and d.get("stage") == "collecting" and d.get("last_customer_at") \
                    and now - d["last_customer_at"] >= minutes * 60:
                t = c.execute("SELECT board FROM tickets WHERE ticket_id=?", (d["ticket_id"],)).fetchone()
                if t and t["board"] == "waiting":
                    out.append(r["phone"])
    return out


# ---------- outbox and audit ----------

def add_outbox(phone: str, text: str, text_en: str, source: str, kind: str, ticket_id: str | None) -> None:
    with db() as c:
        c.execute("INSERT INTO outbox (phone, text, text_en, source, kind, ticket_id, sent_at) VALUES (?,?,?,?,?,?,?)",
                  (phone, text, text_en, source, kind, ticket_id, time.time()))


def conversation(phone: str) -> list[dict]:
    """Inbound and outbound messages for one phone, in time order (for the chat page)."""
    with db() as c:
        inbound = [{"dir": "in", "kind": r["kind"], "text": r["text"], "file": r["file"], "at": r["received_at"], "state": r["state"]}
                   for r in c.execute("SELECT * FROM inbox WHERE phone=?", (phone,))]
        outbound = [{"dir": "out", "kind": r["kind"], "text": r["text"], "text_en": r["text_en"], "source": r["source"],
                     "at": r["sent_at"]} for r in c.execute("SELECT * FROM outbox WHERE phone=?", (phone,))]
    return sorted(inbound + outbound, key=lambda m: m["at"])


def audit(ticket_id: str, actor: str, action: str, detail: dict | None = None) -> None:
    with db() as c:
        c.execute("INSERT INTO audit (ticket_id, actor, action, detail, at) VALUES (?,?,?,?,?)",
                  (ticket_id, actor, action, json.dumps(detail or {}, ensure_ascii=False), time.time()))


def audit_for(ticket_id: str) -> list[dict]:
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM audit WHERE ticket_id=? ORDER BY id", (ticket_id,))]
