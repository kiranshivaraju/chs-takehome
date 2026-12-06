"""The human review step. Every draft work order is approved, edited or rejected by a person; nothing is sent.

Decisions live next to the triage in runs/partB/<night>/review.json, keyed by the item's stable id, with a full
history (who, when, what changed). Approved work orders can be exported as a file, ready to send by whoever sends them.
"""
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from common import config

from . import writer

ACTIONS = {"approve", "edit", "reject", "reopen"}
FIELDS = ("to", "title", "what_to_check", "where", "why_it_matters", "urgency")
_lock = threading.Lock()


class ReviewError(Exception):
    pass


def night_dir(night: str) -> Path:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", night or ""):
        raise ReviewError("night must be a date, YYYY-MM-DD")
    return config.RUNS / "partB" / night


def latest_night() -> str | None:
    base = config.RUNS / "partB"
    nights = sorted(p.name for p in base.glob("*") if (p / "triage.json").exists()) if base.exists() else []
    return nights[-1] if nights else None


def load_triage(night: str) -> dict:
    path = night_dir(night) / "triage.json"
    if not path.exists():
        raise ReviewError(f"no triage for {night}: run python -m part_b.triage first")
    return json.loads(path.read_text())


def load_decisions(night: str) -> dict:
    path = night_dir(night) / "review.json"
    return json.loads(path.read_text()) if path.exists() else {}


def decide(night: str, item_id: str, action: str, who: str, work_order: dict | None = None, note: str = "") -> dict:
    if action not in ACTIONS:
        raise ReviewError(f"action must be one of {sorted(ACTIONS)}")
    if not who.strip():
        raise ReviewError("say who is reviewing")
    triage = load_triage(night)
    item = next((x for x in triage["items"] if x["item_id"] == item_id), None)
    if not item:
        raise ReviewError(f"no item {item_id} in the {night} triage")
    if action == "reject" and not note.strip():
        raise ReviewError("say why it is rejected")
    final, warnings = None, []
    draft = {k: str(item["work_order"][k]) for k in FIELDS}
    if action in ("approve", "edit"):
        sent = {k: str((work_order or {}).get(k, draft[k])) for k in FIELDS}
        if action == "approve" and sent != draft:
            action = "edit"            # changed text is never recorded as "approved as drafted"
        final = draft if action == "approve" else sent
        if action == "edit":
            # a person may write anything, but they are told if it mentions meters or numbers the data does not have
            facts = {"meters": item["meters"], "money": item["money"], "evidence": item["evidence"], "night": night}
            warnings = writer.fact_check({"cause_judgement": {"why": ""}, "work_order": final, "possible_link": None}, facts)
    with _lock:
        decisions = load_decisions(night)
        entry = decisions.setdefault(item_id, {"status": "pending", "history": []})
        entry["status"] = {"approve": "approved", "edit": "approved (edited)", "reject": "rejected", "reopen": "pending"}[action]
        entry["work_order"] = final if action in ("approve", "edit") else None
        entry["history"].append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "who": who.strip(),
                                  "action": action, "note": note.strip(), "warnings": warnings,
                                  "work_order": final})
        path = night_dir(night) / "review.json"
        path.write_text(json.dumps(decisions, ensure_ascii=False, indent=1))
    return {"status": entry["status"], "action": action, "warnings": warnings}


def export_approved(night: str) -> dict:
    """Approved work orders grouped by owner, as one file to hand over. Exporting is not sending."""
    triage, decisions = load_triage(night), load_decisions(night)
    by_owner: dict[str, list] = {}
    for x in triage["items"]:
        d = decisions.get(x["item_id"], {})
        if d.get("status", "").startswith("approved"):
            last = d["history"][-1]
            by_owner.setdefault(d["work_order"]["to"], []).append({
                "item_id": x["item_id"], "rank": x["rank"], "approved_by": last["who"], "approved_at": last["at"],
                "edited": d["status"] == "approved (edited)", **d["work_order"]})
    out = {"night": night, "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "note": "Approved drafts, not sent. Hand to each owner through the normal channel.", "work_orders": by_owner}
    (night_dir(night) / "work_orders_approved.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out
