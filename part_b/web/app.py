"""Part B review page, on its own port (Part A uses 8000):

    .venv/bin/uvicorn part_b.web.app:app --port 8001      then open http://localhost:8001
"""
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from common import config

from .. import review, triage

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="CHS morning triage (Part B)")


def _night(night: str | None) -> str:
    if night is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", night):
        raise HTTPException(400, "night must be a date, YYYY-MM-DD")
    n = night or review.latest_night()
    if not n:
        raise HTTPException(404, "no triage yet: press 'Run triage' or run python -m part_b.triage")
    return n


@app.get("/", response_class=HTMLResponse)
def page():
    return (STATIC / "review.html").read_text()


@app.get("/api/triage")
def get_triage(night: str | None = None):
    n = _night(night)
    try:
        t = review.load_triage(n)
    except review.ReviewError as e:
        raise HTTPException(404, str(e))
    return {**t, "decisions": review.load_decisions(n)}


@app.post("/api/run")
def run_triage():
    """Re-run the triage on the configured night's files (sample data by default). Decisions are kept by item id."""
    try:
        r = triage.run(config.DATA_B)
    except Exception as e:  # show the reason on the page
        raise HTTPException(500, f"triage failed: {e}")
    return {"night": r["night"], "counts": r["counts"], "seconds": r["seconds"], "llm_mode": r["llm_mode"]}


class Decision(BaseModel):
    who: str
    action: str
    note: str = ""
    work_order: dict | None = None


@app.post("/api/items/{item_id}/decision")
def decide(item_id: str, body: Decision, night: str | None = None):
    try:
        return review.decide(_night(night), item_id, body.action, body.who, body.work_order, body.note)
    except review.ReviewError as e:
        raise HTTPException(409, str(e))


@app.post("/api/export")
def export(night: str | None = None):
    return review.export_approved(_night(night))


@app.get("/files/{name}")
def files(name: str, night: str | None = None):
    if name not in ("morning_summary.md", "triage.json", "work_orders_approved.json", "review.json"):
        raise HTTPException(404)
    p = review.night_dir(_night(night)) / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=name)
