"""The only way a message reaches the customer. Two doors, and only one of them may carry a visit time.

  send_assistant       every message the bot writes; refused if it promises a time, arrival, price or cover
  send_confirmation    the dispatcher's visit confirmation; refused unless the ticket was approved by a person

In production both would call the WhatsApp Cloud API; here they write to the outbox table the chat page reads.
"""
from common import runlog

from . import guard, store


class SendRefused(Exception):
    pass


def send_assistant(phone: str, text: str, text_en: str, kind: str, ticket_id: str | None, prewritten: bool = False) -> None:
    """`prewritten`: our own reviewed text (replies.CANNED), not a machine translation, so only the English is checked
    (an English + Arabic message legitimately repeats the emergency number)."""
    problems = guard.promise_violations(text_en) if prewritten else guard.check_assistant_message(text, text_en)
    if problems:
        runlog.event("send_refused", phone=phone, kind=kind, problems=problems, text=text, text_en=text_en)
        raise SendRefused("; ".join(problems))
    store.add_outbox(phone, text, text_en, "assistant", kind, ticket_id)
    runlog.event("sent", phone=phone, source="assistant", kind=kind, text=text, text_en=text_en)


def send_confirmation(ticket_id: str, text: str, text_en: str) -> None:
    t = store.get_ticket(ticket_id)
    if not t or t["board"] != "approved" or not t["visit"] or not t["visit"].get("approved_by"):
        raise SendRefused("a visit confirmation needs a ticket approved by a dispatcher")
    extra = guard.extra_digits(text, text_en)
    if extra:
        raise SendRefused(f"translation added digits {dict(extra)}")
    store.add_outbox(t["phone"], text, text_en, "dispatcher", "visit_confirmation", ticket_id)
    runlog.event("sent", phone=t["phone"], source="dispatcher", kind="visit_confirmation", text=text, text_en=text_en)
