"""Dispatcher actions behind the Kanban board. A person does each of these; every one is audited.

Approve is the only path to a visit confirmation, and it is refused for an unverified sender until the
dispatcher records the call-back (service_policy.md, Verification).
"""
from datetime import date, datetime

from common import config, llm, runlog
from common.llm import AIError

from . import data, guard, outbox, replies, store, visits


class DispatchError(Exception):
    pass


BOARD_COLUMNS = ["waiting", "to_check", "in_review", "approved", "closed"]


def _ticket(ticket_id: str) -> dict:
    t = store.get_ticket(ticket_id)
    if not t:
        raise DispatchError(f"no ticket {ticket_id}")
    return t


def claim(ticket_id: str, who: str) -> None:
    t = _ticket(ticket_id)
    if not store.transition(ticket_id, {"waiting", "to_check"}, board="in_review", claimed_by=who, customer_replied=0):
        now = _ticket(ticket_id)
        raise DispatchError(f"cannot claim: ticket is {now['board']}" + (f" by {now['claimed_by']}" if now["claimed_by"] else ""))
    store.audit(ticket_id, who, "claim", {"from": t["board"]})


def record_callback(ticket_id: str, who: str, note: str = "") -> None:
    _ticket(ticket_id)
    store.update_ticket_fields(ticket_id, callback_done=1)
    store.audit(ticket_id, who, "callback_verified", {"note": note})


def set_priority(ticket_id: str, level: str, who: str) -> None:
    if level not in ("P1", "P2", "P3", "P4"):
        raise DispatchError("priority must be P1-P4")
    t = _ticket(ticket_id)
    store.update_ticket_fields(ticket_id, priority=level)
    store.audit(ticket_id, who, "set_priority", {"from": t["priority"], "to": level,
                                                 "assistant_suggested": t["ticket"]["urgency_suggested"]})


def _parse_visit(day: str, start: str, end: str) -> tuple[date, str, str]:
    try:
        d = date.fromisoformat(day)
        s, e = datetime.strptime(start, "%H:%M"), datetime.strptime(end, "%H:%M")
    except ValueError:
        raise DispatchError("date must be YYYY-MM-DD and times HH:MM")
    if e <= s:
        raise DispatchError("the window must end after it starts")
    if d < config.now().date():
        raise DispatchError("the visit date is in the past")
    return d, start, end


def _sentence(note: str) -> str:
    note = " ".join(note.split())
    if not note:
        return ""
    note = note[0].upper() + note[1:]
    return note if note[-1] in ".!?" else note + "."


def confirmation_english(t: dict, d: date, start: str, end: str, note: str = "") -> str:
    """One idea per line: greeting, the visit, the dispatcher's note, how to change it."""
    name = t["ticket"].get("contact_name") if t["ticket"].get("customer_verified") else None
    lines = [f"Hello{' ' + name if name else ''},",
             f"Your service visit for ticket {t['ticket_id']} is confirmed for "
             f"{d.strftime('%A')} {d.day} {d.strftime('%B %Y')}, between {start} and {end}.",
             _sentence(note),
             "Reply here if you need to change it."]
    return "\n".join(line for line in lines if line)


def preview_confirmation(ticket_id: str, day: str, start: str, end: str, note: str = "") -> dict:
    """What the customer will receive, in their language, plus a back-translation so the dispatcher can check it."""
    t = _ticket(ticket_id)
    d, start, end = _parse_visit(day, start, end)
    runlog.start(f"dispatch_{ticket_id}")
    llm.set_budget(30)  # a slow network must not leave the dispatcher waiting: past this, English + a warning
    try:
        return _preview(ticket_id, t, d, start, end, note)
    finally:
        llm.set_budget(None)


def _preview(ticket_id: str, t: dict, d: date, start: str, end: str, note: str) -> dict:
    text_en = confirmation_english(t, d, start, end, note)
    lang = t["ticket"].get("customer_language")
    lang = None if lang in (None, "und") else lang
    text = replies.translate(text_en, lang)
    back = text_en
    if text != text_en:
        try:
            back = llm.chat_json([{"role": "system", "content": 'Translate into English, literally. Return JSON only: {"text": "..."}'},
                                  {"role": "user", "content": text}],
                                 model=config.CHAT_MODEL, purpose="back_translate", max_tokens=600, schema=replies.TEXT_SCHEMA)["text"]
        except AIError as e:
            back = f"(back-translation unavailable: {e})"
    extra = guard.extra_digits(text, text_en)
    problems = [f"translation added digits {dict(extra)}"] if extra else []
    # the server keeps what was previewed; approve sends exactly this, never text from the browser
    store.update_ticket_fields(ticket_id, draft={"date": d.isoformat(), "start": start, "end": end,
                                                 "text": text, "text_en": text_en, "ok": not problems})
    translation_failed = bool(lang) and lang != "en" and text == text_en  # English customers need no translation
    runlog.event("confirmation_preview", ticket_id=ticket_id, language=lang, translation_failed=translation_failed,
                 text=text, text_en=text_en, back=back, problems=problems)
    return {"text": text, "text_en": text_en, "back_translation_en": back, "language": lang or "en",
            "translated": text != text_en, "translation_failed": translation_failed, "problems": problems,
            "warnings": visits.check(t, d, start, end)}


def suggest_visit(ticket_id: str) -> dict:
    return visits.suggest(_ticket(ticket_id))


def approve(ticket_id: str, who: str, day: str, start: str, end: str) -> None:
    """Sends the message the dispatcher previewed for this exact visit. A P1 can be approved from any open column."""
    t = _ticket(ticket_id)
    if not t["ticket"]["customer_verified"] and not t["callback_done"]:
        raise DispatchError("unverified sender: record the call-back before booking")
    d, start, end = _parse_visit(day, start, end)
    draft = t["draft"] or {}
    if (draft.get("date"), draft.get("start"), draft.get("end")) != (d.isoformat(), start, end) or not draft.get("ok"):
        raise DispatchError("the previewed message does not match the visit entered; preview it again")
    visit = {"date": d.isoformat(), "start": start, "end": end, "approved_by": who}
    if not store.transition(ticket_id, {"waiting", "to_check", "in_review"}, board="approved", visit=visit,
                            claimed_by=who, customer_replied=0, draft=None):
        raise DispatchError(f"cannot approve: ticket is {_ticket(ticket_id)['board']} (rescheduling is not supported yet)")
    store.audit(ticket_id, who, "approve", {"visit": visit, "message": draft["text"], "message_en": draft["text_en"]})
    runlog.start(f"dispatch_{ticket_id}")
    runlog.event("dispatcher_approve", ticket_id=ticket_id, who=who, visit=visit)
    outbox.send_confirmation(ticket_id, draft["text"], draft["text_en"])


def close(ticket_id: str, who: str, reason: str, duplicate_of: str | None = None) -> None:
    t = _ticket(ticket_id)
    store.update_ticket_fields(ticket_id, board="closed")
    store.audit(ticket_id, who, "close", {"from": t["board"], "reason": reason, "duplicate_of": duplicate_of})


# ---------- tickets from CHS's existing system (open_tickets.json): read-only here ----------

def existing_tickets() -> list[dict]:
    """Shaped like board rows so they sit on the board. The old system records no priority, so they show as P3
    with a badge saying so; booked ones go to Approved, the rest to In review (someone already owns them)."""
    out = []
    linked = {}
    for t in store.list_tickets():
        if t["ticket"].get("duplicate_of"):
            linked.setdefault(t["ticket"]["duplicate_of"], []).append(
                {"ticket_id": t["ticket_id"], "merged": t["board"] == "closed"})
    for t in data.open_tickets_all():
        cust = data.customer_by_id(t["customer_id"]) or {}
        machine = data.machine_by_serial(t["machine_serial"]) or {}
        visit = t.get("visit_confirmed_by_dispatcher")
        out.append({
            "ticket_id": t["ticket_id"], "existing": True, "phone": None, "priority": "P3",
            "board": "approved" if visit else "in_review", "claimed_by": None, "callback_done": 1,
            "customer_replied": 0, "created_at": datetime.fromisoformat(t["created_at"]).timestamp(),
            "visit": {"date": visit, "start": "", "end": ""} if visit else None,
            "status_text": t["status"], "linked": linked.get(t["ticket_id"], []),
            "ticket": {"issue_summary_en": t["summary_en"], "contact_name": cust.get("name"), "customer_verified": True,
                       "customer_id": t["customer_id"], "site_id": t["site_id"], "machine_serial": t["machine_serial"],
                       "machine_type": machine.get("type"), "urgency_suggested": "P3", "missing_info": [],
                       "customer_language": "", "safety_concern": False, "duplicate_of": None,
                       "customer_requested_time": None},
        })
    return out


def existing_ticket(ticket_id: str) -> dict | None:
    return next((t for t in existing_tickets() if t["ticket_id"] == ticket_id), None)


def merge(ticket_id: str, who: str) -> None:
    """Close a new ticket as a duplicate of the open job it matches, and tell the customer which job covers it."""
    t = _ticket(ticket_id)
    into = t["ticket"].get("duplicate_of")
    if not into or not (existing_ticket(into) or store.get_ticket(into)):
        raise DispatchError("this ticket is not linked to an open job")
    if not store.transition(ticket_id, {"waiting", "to_check", "in_review"}, board="closed"):
        raise DispatchError(f"cannot merge: ticket is {_ticket(ticket_id)['board']}")
    store.audit(ticket_id, who, "merge", {"into": into})
    runlog.start(f"dispatch_{ticket_id}")
    text_en = (f"Thank you. This is already being handled under your open request {into}. "
               "I have added your message to it, and the dispatcher will update you.")
    lang = t["ticket"].get("customer_language")
    text = replies.translate(text_en, None if lang in (None, "und") else lang)
    outbox.send_assistant(t["phone"], text, text_en, "merged", ticket_id)


def board() -> dict:
    """Tickets grouped column -> priority row, oldest first in each cell. Existing-system jobs included, read-only."""
    grid = {c: {p: [] for p in ("P1", "P2", "P3", "P4")} for c in BOARD_COLUMNS}
    for t in store.list_tickets() + existing_tickets():  # placeholder rows of tickets still being created are skipped
        grid[t["board"]][t["priority"]].append(t)
    for col in grid.values():
        for cell in col.values():
            cell.sort(key=lambda x: x["created_at"])
    return grid
