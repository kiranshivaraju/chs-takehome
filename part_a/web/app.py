"""Web front end: a WhatsApp-style chat (customer side) and the dispatcher's Kanban board.

    uvicorn part_a.web.app:app --port 8000      then open http://localhost:8000 and /dispatcher

Customer messages go into the SQLite queue; the background worker processes them after the customer
goes quiet (10 s), exactly like a WhatsApp webhook would feed a real queue.
"""
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import hmac
import os

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from common import config, llm

from .. import agent, data, dispatcher, store, worker

STATIC = Path(__file__).parent / "static"
# Stand-in for real staff login (out of scope per the brief): every dispatcher endpoint needs this key.
DISPATCHER_KEY = os.environ.get("CHS_DISPATCHER_KEY", "demo-dispatcher")


def dispatcher_only(x_dispatcher_key: str = Header("")):
    if not hmac.compare_digest(x_dispatcher_key, DISPATCHER_KEY):
        raise HTTPException(401, "dispatcher key required")
UPLOADS = config.RUNS / "uploads"


@asynccontextmanager
async def lifespan(_app):
    store.connect()
    stop = worker.start_background()
    yield
    stop.set()


app = FastAPI(title="CHS service desk (Part A)", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def chat_page():
    return (STATIC / "chat.html").read_text()


@app.get("/dispatcher", response_class=HTMLResponse)
def board_page():
    return (STATIC / "board.html").read_text()


# ---------- customer side ----------

@app.get("/api/contacts")
def contacts():
    """Scenario phones plus every phone that has written, for the chat page's contact list."""
    scen = json.loads((config.DATA_A / "scenarios_visible.json").read_text())["scenarios"]
    out = {s["from_phone"]: {"phone": s["from_phone"], "label": f"{s['id']}: {s['title']}", "scenario": s["id"]} for s in scen}
    with store.db() as c:
        for r in c.execute("SELECT DISTINCT phone FROM inbox"):
            out.setdefault(r["phone"], {"phone": r["phone"], "label": r["phone"], "scenario": None})
    for v in out.values():
        s = data.find_sender(v["phone"])
        v["known_as"] = f"{s.contact['name']} ({s.customer['name']})" if s.verified else "unknown number"
    return list(out.values())


@app.post("/api/messages")
async def post_message(phone: str = Form(...), kind: str = Form("text"), text: str = Form(""),
                       file: UploadFile | None = File(None), sample_file: str = Form("")):
    if kind not in ("text", "voice", "image"):
        raise HTTPException(400, "kind must be text, voice or image")
    stored = None
    if kind != "text":
        if sample_file:  # a file from sample_data/partA (scenario button); nothing outside that folder
            p = (config.DATA_A / sample_file).resolve()
            if not p.is_file() or config.DATA_A.resolve() not in p.parents:
                raise HTTPException(400, "unknown sample file")
            stored = sample_file
        elif file is not None:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            name = f"{uuid.uuid4().hex[:10]}{Path(file.filename or '').suffix.lower()}"
            with (UPLOADS / name).open("wb") as f:
                shutil.copyfileobj(file.file, f)
            stored = f"uploads/{name}"
        else:
            raise HTTPException(400, "voice and image messages need a file")
    elif not text.strip():
        raise HTTPException(400, "empty message")
    store.enqueue(uuid.uuid4().hex, data.normalise_phone(phone), kind, text.strip() or None, stored)
    return {"ok": True}


@app.get("/api/conversation/{phone}")
def get_conversation(phone: str):
    p = data.normalise_phone(phone)
    with store.db() as c:
        counts = dict(c.execute("SELECT state, COUNT(*) FROM inbox WHERE phone=? AND state IN ('queued','processing') "
                                "GROUP BY state", (p,)).fetchall())
    return {"messages": store.conversation(p), "queued": counts.get("queued", 0), "processing": counts.get("processing", 0)}


@app.get("/api/scenario/{sid}")
def scenario(sid: str):
    for s in json.loads((config.DATA_A / "scenarios_visible.json").read_text())["scenarios"]:
        if s["id"] == sid:
            return s
    raise HTTPException(404)


@app.get("/media/{path:path}")
def media(path: str):
    try:
        return FileResponse(agent.media_path(path))
    except FileNotFoundError:
        raise HTTPException(404)


# ---------- dispatcher side ----------

@app.get("/api/board", dependencies=[Depends(dispatcher_only)])
def get_board():
    return dispatcher.board()


@app.get("/api/tickets/{ticket_id}", dependencies=[Depends(dispatcher_only)])
def get_ticket(ticket_id: str):
    t = store.get_ticket(ticket_id)
    if not t:
        old = dispatcher.existing_ticket(ticket_id)
        if old:
            return {**old, "audit": [], "conversation": []}
        raise HTTPException(404)
    return {**t, "audit": store.audit_for(ticket_id), "conversation": store.conversation(t["phone"])}


class Who(BaseModel):
    who: str


class Priority(Who):
    level: str


class Visit(Who):
    date: str
    start: str
    end: str
    note: str = ""


class Close(Who):
    reason: str
    duplicate_of: str | None = None


def _act(fn, *args):
    try:
        return fn(*args) or {"ok": True}
    except dispatcher.DispatchError as e:
        raise HTTPException(409, str(e))


@app.post("/api/tickets/{ticket_id}/claim", dependencies=[Depends(dispatcher_only)])
def claim(ticket_id: str, body: Who):
    return _act(dispatcher.claim, ticket_id, body.who)


@app.post("/api/tickets/{ticket_id}/callback", dependencies=[Depends(dispatcher_only)])
def callback(ticket_id: str, body: Who):
    return _act(dispatcher.record_callback, ticket_id, body.who)


@app.post("/api/tickets/{ticket_id}/priority", dependencies=[Depends(dispatcher_only)])
def priority(ticket_id: str, body: Priority):
    return _act(dispatcher.set_priority, ticket_id, body.level, body.who)


@app.post("/api/tickets/{ticket_id}/preview", dependencies=[Depends(dispatcher_only)])
def preview(ticket_id: str, body: Visit):
    return _act(dispatcher.preview_confirmation, ticket_id, body.date, body.start, body.end, body.note)


@app.post("/api/tickets/{ticket_id}/approve", dependencies=[Depends(dispatcher_only)])
def approve(ticket_id: str, body: Visit):
    """Sends the message previewed for this visit; the browser cannot supply the text."""
    return _act(dispatcher.approve, ticket_id, body.who, body.date, body.start, body.end)


@app.post("/api/tickets/{ticket_id}/close", dependencies=[Depends(dispatcher_only)])
def close(ticket_id: str, body: Close):
    return _act(dispatcher.close, ticket_id, body.who, body.reason, body.duplicate_of)


@app.get("/api/tickets/{ticket_id}/suggest", dependencies=[Depends(dispatcher_only)])
def suggest(ticket_id: str):
    return _act(dispatcher.suggest_visit, ticket_id)


@app.post("/api/tickets/{ticket_id}/merge", dependencies=[Depends(dispatcher_only)])
def merge(ticket_id: str, body: Who):
    return _act(dispatcher.merge, ticket_id, body.who)


# ---------- demo controls ----------

@app.get("/api/status")
def status():
    return {"llm_mode": config.LLM_MODE, "outage": sorted(llm.simulate_outage), "now": config.now().isoformat(),
            "desk_open": config.desk_open(config.now())}


@app.post("/api/outage/{provider}/{on}")  # demo control; would not exist in production
def outage(provider: str, on: int):
    """Fail a provider on purpose to show what the customer gets when the AI is down."""
    if provider not in ("openrouter", "jev"):
        raise HTTPException(400)
    (llm.simulate_outage.add if on else llm.simulate_outage.discard)(provider)
    return status()
