"""The conversation loop: one batch of customer messages in, one reply and an updated ticket out.

  understand (LLM)  -> facts          voice, photos, text into English facts
  look up (code)    -> who / which    verification, machine ladder, open tickets
  judge (Jev)       -> urgency        plus hazard, with Gemini as second opinion
  decide (code)     -> status, what to ask, which template
  reply             -> template in English, translated, promise-filtered, sent
"""
import re
import subprocess
import time
from pathlib import Path

from common import config, llm, runlog
from common.llm import AIError

from . import data, outbox, replies, store, ticket, understand, urgency
from .case import CaseFile, machine_record, merge_facts, missing_items, new_case, resolve_machine


LANG_CODE = re.compile(r"[a-z]{2,3}(-[a-z]{2,4})?")


def media_path(file: str) -> Path:
    """Customer media lives in the sample data or runs/uploads, nowhere else (not the database, not the logs).
    Used by the agent to read media and by the web app to serve it."""
    for base, allowed in ((config.DATA_A, config.DATA_A), (config.RUNS, config.RUNS / "uploads")):
        p = (base / file).resolve()
        if p.is_file() and allowed.resolve() in p.parents:
            return p
    raise FileNotFoundError(file)




def _case_summary(case: CaseFile) -> str:
    bits = []
    if case.symptoms:
        bits.append("Symptoms: " + "; ".join(case.symptoms))
    if case.machine_serial:
        bits.append(f"Machine: {case.machine_type} {case.machine_serial} ({case.machine_match})")
    elif case.machine_type:
        bits.append(f"Machine described: {case.machine_type}")
    if case.error_codes:
        bits.append("Codes: " + ", ".join(case.error_codes))
    if case.business_impact:
        bits.append("Impact: " + case.business_impact)
    return ". ".join(bits)


def _reply_language(case: CaseFile, sender) -> str | None:
    """The language they actually used; the record is only a fallback when we understood nothing."""
    if case.language:
        return case.language
    return sender.customer.get("language_preference") if sender.verified else None


def _understand_inputs(case: CaseFile, msgs: list[dict]):
    """Text stays text; voice is transcribed, photos are read. Returns (items, photo_serials, unclear, languages)."""
    items, photo_serials, unclear, langs = [], [], [], []
    for m in msgs:
        if m.get("reread") and m["kind"] != "text":  # sent during an outage: replace the "Not processed" entry
            case.attachments = [a for a in case.attachments if a["file"] != m["file"]]
        if m["kind"] == "text" and (m.get("text") or "").strip():
            if not m.get("reread"):  # already stored when it arrived during the outage
                case.original_messages.append(m["text"])
            items.append({"type": "text", "text": m["text"]})
        elif m["kind"] in ("voice", "image") and not _media_ok(m["file"]):
            case.attachments.append({"type": m["kind"], "file": m["file"], "description_en": "File could not be opened",
                                     "transcript_original": None, "transcript_en": None})
            unclear.append("voice note" if m["kind"] == "voice" else "photo")
        elif m["kind"] == "voice":
            try:
                tr = understand.transcribe(media_path(m["file"]))
            except subprocess.CalledProcessError:  # ffmpeg could not decode it: not audio
                case.attachments.append({"type": "voice", "file": m["file"], "description_en": "Voice note: file is not playable audio",
                                         "transcript_original": None, "transcript_en": None})
                unclear.append("voice note")
                continue
            ok = bool(tr.get("intelligible")) and bool(tr.get("transcript_original"))
            case.attachments.append({"type": "voice", "file": m["file"],
                                     "description_en": "Voice note" if ok else "Voice note: could not be understood",
                                     "transcript_original": tr.get("transcript_original") if ok else None,
                                     "transcript_en": tr.get("transcript_en") if ok else None})
            if ok:
                case.original_messages.append(f"[voice note] {tr['transcript_original']}")
                items.append({"type": "voice_transcript", "original": tr["transcript_original"], "english": tr["transcript_en"]})
                if tr.get("language"):
                    langs.append(tr["language"])
            else:
                unclear.append("voice note")
        elif m["kind"] == "image":
            img = understand.read_image(media_path(m["file"]))
            case.attachments.append({"type": "image", "file": m["file"], "description_en": img.get("description_en") or "Photo",
                                     "transcript_original": None, "transcript_en": None})
            if img.get("readable"):
                if img.get("serial"):
                    photo_serials.append(img["serial"])
                items.append({"type": "photo_findings", "serial": img.get("serial"), "model": img.get("model"),
                              "error_codes": img.get("error_codes") or [], "description": img.get("description_en")})
            else:
                unclear.append("photo")
    return items, photo_serials, unclear, langs


def _media_ok(file: str | None) -> bool:
    try:
        return bool(file) and media_path(file).stat().st_size > 0
    except OSError:
        return False


def _send(case: CaseFile, kind: str, lang: str | None, **kw) -> tuple[str, str]:
    text, text_en = replies.render(kind, case, lang, **kw)
    try:
        outbox.send_assistant(case.phone, text, text_en, kind, case.ticket_id)
    except outbox.SendRefused:
        text, text_en = replies.canned("received", lang)
        outbox.send_assistant(case.phone, text, text_en, "received", case.ticket_id, prewritten=True)
    return text, text_en


def _save_ticket(case: CaseFile, sender, status: str, update: bool) -> dict:
    if not case.ticket_id:
        case.ticket_id = store.new_ticket_id()
        update = False
    t = ticket.build(case, sender, status)
    store.upsert_ticket(case.ticket_id, case.phone, t, customer_update=update)
    runlog.event("ticket", ticket_id=case.ticket_id, ticket=t)
    return t


def process_batch(phone: str, msgs: list[dict]) -> dict:
    """Entry point for the worker and the scenario runner. Never raises for AI failures."""
    sender = data.find_sender(phone)
    runlog.start(f"conv_{sender.phone.lstrip('+')}")
    raw = store.load_case(sender.phone)
    case = CaseFile.from_dict(raw) if raw else new_case(sender)
    if case.ticket_id and (t := store.get_ticket(case.ticket_id)) and t["board"] == "closed":
        case = new_case(sender)  # earlier job is closed: this is a new request
    # an approved (booked) job stays the open conversation: replies such as "can you make it 4pm?" are flagged on it
    first_turn = not case.original_messages and not case.attachments
    msgs = [m for m in msgs if not m.get("msg_id") or m["msg_id"] not in case.processed_ids]  # WhatsApp re-delivery
    if not msgs:
        return {"ticket_id": case.ticket_id, "status": None, "reply_kind": "none", "reply": "", "reply_en": ""}
    before = case.to_dict()  # to undo a half-finished batch
    case.last_customer_at = time.time()
    runlog.event("batch_in", phone=sender.phone, verified=sender.verified, customer_id=sender.customer_id,
                 unread_from_outage=len(case.unread), messages=[{k: m.get(k) for k in ("kind", "text", "file")} for m in msgs])
    llm.set_budget(config.BATCH_AI_BUDGET_SECONDS)  # a slow or flaky network must not leave the customer waiting
    try:
        outcome = _handle(case, sender, case.unread + msgs, first_turn)
        case.unread = []  # messages missed during an outage have now been read
    except AIError as e:
        outcome = _ai_down(case, sender, msgs, e, before)
    except Exception:
        # a bug: undo this batch so the worker's retry processes it once, cleanly, and replies; keep a ticket number
        # already created so the retry cannot open a second ticket
        ticket_id = case.ticket_id
        case = CaseFile.from_dict(before)
        case.ticket_id = ticket_id
        store.save_case(sender.phone, case.to_dict())
        raise
    finally:
        llm.set_budget(None)
    case.processed_ids += [m["msg_id"] for m in msgs if m.get("msg_id")]
    store.save_case(sender.phone, case.to_dict())
    runlog.event("outcome", **outcome)
    return outcome


def _handle(case: CaseFile, sender, msgs: list[dict], first_turn: bool) -> dict:
    items, photo_serials, unclear, langs = _understand_inputs(case, msgs)

    facts = {}
    if items:
        machine_options = [{"serial": m["serial"], "type": m["type"], "location": m["location_in_site"]}
                           for m in data.machines_at(sender.site_ids)] if sender.verified else []
        facts = understand.extract(items, case.last_asked, _case_summary(case), machine_options)
    if not items or (not facts.get("usable") and not photo_serials):
        if case.stage == "submitted" and not unclear:
            # "thanks", "ok" after the ticket is logged: nothing to act on, nothing to reply, but the dispatcher sees it
            _save_ticket(case, sender, _status_now(case), update=True)
            return {"ticket_id": case.ticket_id, "status": None, "reply_kind": "none", "reply": "", "reply_en": ""}
        return _unclear(case, sender, unclear or ["message"])

    case.unclear_streak = 0
    for lang in [facts.get("language"), *langs]:
        if isinstance(lang, str) and LANG_CODE.fullmatch(lang.strip().lower()):
            lang = lang.strip().lower()
            case.languages.append(lang)
            break
    merge_facts(case, facts)
    resolve_machine(case, sender, facts, photo_serials)
    machine = machine_record(case)
    _check_duplicates(case, sender)

    ask_safety = False
    if case.symptoms:
        a = urgency.assess(case, machine)
        case.urgency, case.urgency_reason, case.urgency_source = a["urgency"], a["reason"].strip(), a["source"]
        if a["hazard"] == "yes":
            case.safety = True
        elif a["hazard"] == "unsure":
            if case.safety_check_asked:  # asked once already and still unclear: lean to safety
                case.safety = True
                case.note("Safety still unclear after asking the customer; escalated as a precaution.")
            else:
                ask_safety = case.safety_check_asked = True
        if case.safety:
            case.urgency = "P1"

    missing = missing_items(case, sender)
    lang = _reply_language(case, sender)
    common_kw = dict(greet=first_turn, desk_open=config.desk_open(config.now()), unclear_parts=unclear)
    ask: list[str] = []
    was_submitted = case.stage == "submitted"

    if case.safety and not case.escalation_sent:
        status, kind, case.stage = "escalated_to_human_now", "safety", "submitted"
        common_kw.update(greet=False, unclear_parts=[])
    elif ask_safety:
        status, kind = ("escalated_to_human_now" if case.urgency == "P1" else "needs_info"), "safety_check"
        ask = ["safety_check"]
    elif case.urgency == "P1" and case.urgency_source != "not_assessed" and not case.escalation_sent:
        status, kind, case.stage = "escalated_to_human_now", "escalated", "submitted"
    elif was_submitted:
        status, kind = _status_now(case), "updated"
    elif not (askable := [i for i in missing if not case.asked.get(i)]) or case.rounds >= config.MAX_QUESTION_ROUNDS:
        # nothing left we may ask (never the same thing twice) or out of rounds: hand over
        status, kind, case.stage = "pending_dispatcher_review", "logged", "submitted"
    else:
        status, kind = "needs_info", "ask"
        ask = askable[:2]
        if len(ask) < 2 and case.symptoms and not case.error_codes and not case.asked.get("error_code"):
            ask.append("error_code")
        case.rounds += 1
    if case.urgency_source == "not_assessed":  # outage placeholder, nothing has judged it yet: keep it at the top
        status = "escalated_to_human_now"
    if kind in ("safety", "escalated"):
        case.escalation_sent = True
    case.last_asked = ask
    for item in ask:
        case.asked[item] = case.asked.get(item, 0) + 1

    options = []
    if "machine_choice" in ask:
        options = [data.machine_by_serial(s) for s in case.machine_candidates]
    elif "machine_confirm" in ask and machine:
        options = [machine]
    t = _save_ticket(case, sender, status, update=not first_turn)
    text, text_en = _send(case, kind, lang, ask=ask, machine_options=options, **common_kw)
    return {"ticket_id": case.ticket_id, "status": t["status"], "urgency": t["urgency_suggested"], "reply_kind": kind,
            "reply": text, "reply_en": text_en, "missing": t["missing_info"]}


def _status_now(case: CaseFile) -> str:
    return "escalated_to_human_now" if case.safety or case.urgency == "P1" else "pending_dispatcher_review"


def _check_duplicates(case: CaseFile, sender) -> None:
    open_tickets = data.open_tickets_for(sender.customer_id if sender.verified else None)
    for t in open_tickets:
        if case.machine_serial and t["machine_serial"] == case.machine_serial:
            case.duplicate_of = t["ticket_id"]
            case.note(f"Possible duplicate of {t['ticket_id']} (same machine; '{t['summary_en']}'; status: {t['status']}; "
                      f"visit: {t['visit_confirmed_by_dispatcher'] or 'not booked'}).")
            return
    if open_tickets and not case.machine_serial:
        case.note("Customer has open tickets: " + ", ".join(f"{t['ticket_id']} ({t['machine_serial']})" for t in open_tickets) + ".")


def _unclear(case: CaseFile, sender, parts: list[str]) -> dict:
    """Nothing usable this turn: ask to resend; after MAX_UNCLEAR_STREAK in a row, hand to a human."""
    case.unclear_streak += 1
    lang = _reply_language(case, sender)
    if case.unclear_streak >= config.MAX_UNCLEAR_STREAK:
        case.note(f"Customer's last {case.unclear_streak} messages could not be understood ({', '.join(parts)}). Please call them.")
        case.stage = "submitted"
        t = _save_ticket(case, sender, "pending_dispatcher_review", update=True)
        text, text_en = _send(case, "handoff_unclear", lang, greet=False)
        return {"ticket_id": case.ticket_id, "status": t["status"], "reply_kind": "handoff_unclear", "reply": text, "reply_en": text_en}
    text, text_en = _send(case, "resend", lang, greet=False)
    if case.ticket_id:  # keep the ticket's attachments in step
        _save_ticket(case, sender, "needs_info" if case.stage == "collecting" else "pending_dispatcher_review", update=True)
    return {"ticket_id": case.ticket_id, "status": None, "reply_kind": "resend", "reply": text, "reply_en": text_en}


def _ai_down(case: CaseFile, sender, msgs: list[dict], error: AIError, before: dict) -> dict:
    """AI failed after retries and fallbacks. No guessing from words: nothing can read the message, so
    every customer gets the pre-written reply with a conditional safety line, and the ticket goes to the top of
    the board for a person to read now. The new messages are kept as unread and re-read when the AI is back."""
    # undo any half-read state from this attempt, then store the new messages as they arrived
    case.original_messages, case.attachments = list(before["original_messages"]), list(before["attachments"])
    for m in msgs:
        if m["kind"] == "text" and (m.get("text") or "").strip():
            case.original_messages.append(m["text"])
        elif m["kind"] in ("voice", "image"):
            case.attachments.append({"type": m["kind"], "file": m["file"], "description_en": "Not processed: AI service unavailable",
                                     "transcript_original": None, "transcript_en": None})
    case.unread += [{**m, "reread": True} for m in msgs]
    case.note(f"AI service unavailable while processing the latest messages ({str(error)[:80]}). Read them and call the customer.")
    if not case.urgency:  # never assessed: unread messages could be an emergency, so a person reads them first
        case.urgency, case.urgency_source = "P1", "not_assessed"
        case.urgency_reason = ("Not assessed: the AI was unavailable, so this is shown at the top until a person "
                               "reads the messages. Lower it after reading.")
    t = _save_ticket(case, sender, _status_now(case), update=True)  # an earlier assessment is kept, never downgraded
    text, text_en = replies.canned("received_safety", _reply_language(case, sender))
    try:
        outbox.send_assistant(case.phone, text, text_en, "received", case.ticket_id, prewritten=True)
    except outbox.SendRefused as e:  # must not crash the batch: the ticket is already on the board
        case.note(f"Pre-written reply was refused ({e}); nothing was sent. Call the customer.")
        _save_ticket(case, sender, _status_now(case), update=True)
        text = text_en = ""
    return {"ticket_id": case.ticket_id, "status": t["status"], "reply_kind": "ai_down", "reply": text, "reply_en": text_en,
            "error": str(error)}


def on_silence(phone: str) -> None:
    """Customer stopped answering: move the ticket to the dispatcher with a needs-more-info tag."""
    raw = store.load_case(phone)
    if not raw:
        return
    case, sender = CaseFile.from_dict(raw), data.find_sender(phone)
    runlog.start(f"silence_{phone.lstrip('+')}")
    case.stage = "submitted"
    case.note(f"Customer silent for {config.CUSTOMER_SILENCE_MINUTES:.0f} min; moved to the dispatcher with the details we have.")
    _save_ticket(case, sender, "pending_dispatcher_review", update=False)
    store.save_case(phone, case.to_dict())
