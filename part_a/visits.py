"""Visit-time suggestions and checks for the dispatcher. Suggestions only: the dispatcher picks and approves.

Rules:
  - 24x7 contract: any day, any time. Otherwise CHS working hours, Mon-Fri 08:00-17:00.
  - The site's access hours, when its free-text access note states them ("Reception open 09:00-19:00 Mon-Sat").
  - The date follows urgency and the contract's response target; the customer's requested time is used when it fits.
Breaking a rule is a warning shown before approval, not a block: the dispatcher may agree an exception with the customer.
"""
import os
import re
from datetime import date, datetime, time, timedelta

from common import config, llm, runlog
from common.llm import AIError

from . import data

WORK_DAYS = {0, 1, 2, 3, 4}
WORK_HOURS = (time(8, 0), time(17, 0))
WINDOW = timedelta(hours=2)
DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def access_hours(note: str) -> dict | None:
    """'Reception open 09:00-19:00 Mon-Sat' -> {open, close, days}. None if the note states no hours."""
    m = re.search(r"(\d{1,2}):(\d{2})\s*[-–]\s*(\d{1,2}):(\d{2})", note or "")
    if not m:
        return None
    days = set(range(7))
    d = re.search(r"\b(mon|tue|wed|thu|fri|sat|sun)\w*\s*[-–]\s*(mon|tue|wed|thu|fri|sat|sun)\w*", note, re.IGNORECASE)
    if d:
        a, b = DAY_NAMES.index(d.group(1).lower()), DAY_NAMES.index(d.group(2).lower())
        days = {i % 7 for i in range(a, a + ((b - a) % 7) + 1)}
    return {"open": time(int(m.group(1)), int(m.group(2))), "close": time(int(m.group(3)), int(m.group(4))), "days": days}


def rules(t: dict) -> dict:
    tk = t["ticket"]
    contract_id = tk.get("contract_level_on_record")
    contract = data.contract(contract_id) if contract_id else None
    site = data.site(tk["site_id"]) if tk.get("site_id") else None
    note = (site or {}).get("access_notes") or ""
    return {"contract": contract_id, "any_time": bool(contract and "24x7" in contract["label"]),
            "response_hours": contract["response_target_hours"] if contract else None,
            "access": access_hours(note), "access_note": note}


def _days_text(days: set) -> str:
    if days == set(range(7)):
        return "daily"
    return ", ".join(DAY_NAMES[i].capitalize() for i in sorted(days))


def check(t: dict, d: date, start: str, end: str) -> list[str]:
    """Warnings for the dispatcher before approving this visit."""
    r, s, e = rules(t), time.fromisoformat(start), time.fromisoformat(end)
    warnings = []
    if not r["any_time"] and (d.weekday() not in WORK_DAYS or s < WORK_HOURS[0] or e > WORK_HOURS[1]):
        warnings.append(f"Outside working hours (Mon-Fri 08:00-17:00), and the contract is {r['contract'] or 'none'}: "
                        "only a 24x7 contract covers any day and time. Agree this with the customer first.")
    a = r["access"]
    if a and (d.weekday() not in a["days"] or s < a["open"] or e > a["close"]):
        warnings.append(f"Outside the site's access hours ({a['open']:%H:%M}-{a['close']:%H:%M} {_days_text(a['days'])}): "
                        f"'{r['access_note']}'.")
    return warnings


def _allowed(r: dict, day: date) -> tuple[time, time] | None:
    """Earliest start and latest end allowed on this day, or None if the day is not allowed."""
    lo, hi = (time(0, 0), time(23, 59)) if r["any_time"] else WORK_HOURS
    if not r["any_time"] and day.weekday() not in WORK_DAYS:
        return None
    if r["access"]:
        if day.weekday() not in r["access"]["days"]:
            return None
        lo, hi = max(lo, r["access"]["open"]), min(hi, r["access"]["close"])
    return (lo, hi) if datetime.combine(day, lo) + WINDOW <= datetime.combine(day, hi) else None


def _first_slot(r: dict, earliest: datetime) -> tuple[date, time]:
    day = earliest.date()
    for _ in range(14):
        allowed = _allowed(r, day)
        if allowed:
            start = max(allowed[0], earliest.time()) if day == earliest.date() else allowed[0]
            if datetime.combine(day, start) + WINDOW <= datetime.combine(day, allowed[1]):
                return day, start
        day += timedelta(days=1)
    return earliest.date(), earliest.time()


def _round_up(dt: datetime, minutes: int = 30) -> datetime:
    dt = dt.replace(second=0, microsecond=0)
    extra = (-dt.minute) % minutes
    return dt + timedelta(minutes=extra)


PARSE_SCHEMA = llm.schema(["date", "time", "kind"], date=llm.STR_OR_NULL, time=llm.STR_OR_NULL,
                          kind={"enum": ["at", "by", "after", None]})
_parsed: dict = {}


def parse_requested(text: str, sent_at: datetime) -> dict | None:
    """The customer's own words ('آج دوپہر تین بجے تک') -> {date, time, kind}. None if it cannot be read."""
    key = (text, sent_at.date())
    if key not in _parsed:
        try:
            out = llm.chat_json([{"role": "system", "content":
                                  f"A customer sent this on {sent_at:%A %Y-%m-%d %H:%M} (Dubai time), asking for a visit time. "
                                  "Convert it to a date and time. If they give no clock time or day (e.g. only 'asap', "
                                  "'urgent'), return nulls. Return JSON only: "
                                  '{"date": "YYYY-MM-DD" or null, "time": "HH:MM" (24 h) or null, '
                                  '"kind": "at" | "by" (before that time) | "after" | null}'},
                                 {"role": "user", "content": text}],
                                model=config.CHAT_MODEL, purpose="parse_requested_time", max_tokens=200, schema=PARSE_SCHEMA)
            _parsed[key] = out if out.get("date") and out.get("time") else None
        except AIError:
            _parsed[key] = None
    return _parsed[key]


def suggest(t: dict) -> dict:
    """A starting point for the approve form, with the reasons in plain words."""
    r, now = rules(t), config.now()
    why = []
    requested = t["ticket"].get("customer_requested_time")
    if requested:
        sent_at = now if os.environ.get("CHS_NOW") else datetime.fromtimestamp(t["created_at"], config.DUBAI)
        p = parse_requested(requested, sent_at)
        if p:
            try:
                d, at = date.fromisoformat(p["date"]), time.fromisoformat(p["time"])
                start = (datetime.combine(d, at) - WINDOW) if p["kind"] == "by" else datetime.combine(d, at)
                s, e = start.time().strftime("%H:%M"), (start + WINDOW).time().strftime("%H:%M")
                # an hour's notice at least: nobody can be on site "now"
                if start.replace(tzinfo=config.DUBAI) >= now + timedelta(hours=1) and not check(t, start.date(), s, e):
                    return {"date": start.date().isoformat(), "start": s, "end": e,
                            "why": [f"Customer asked for '{requested}' ({p['kind'] or 'at'} {p['time']} on {p['date']})."]}
                why.append(f"Customer asked for '{requested}', but that is too soon, past, or outside the allowed hours.")
            except ValueError:
                pass
    level = t["priority"]
    if level == "P1":
        earliest = _round_up(now + timedelta(hours=1))
        why.append("Emergency: earliest possible slot" + (f" (contract response target {r['response_hours']} h)." if r["response_hours"] else "."))
    elif level == "P2":
        earliest = _round_up(now + timedelta(hours=2))
        why.append("High: earliest slot from two hours from now.")
    else:
        earliest = datetime.combine((now + timedelta(days=1)).date(), time(0, 0), tzinfo=config.DUBAI)
        why.append("Normal or low: next working day, from opening time.")
    d, s = _first_slot(r, earliest.replace(tzinfo=None))
    e = (datetime.combine(d, s) + WINDOW).time()
    why.append("24x7 contract: any day and time allowed." if r["any_time"]
               else f"Contract {r['contract'] or 'none'}: working hours Mon-Fri 08:00-17:00.")
    if r["access"]:
        why.append(f"Site access {r['access']['open']:%H:%M}-{r['access']['close']:%H:%M} {_days_text(r['access']['days'])}.")
    elif r["access_note"]:
        why.append(f"Site access note: '{r['access_note']}'.")
    runlog.event("visit_suggested", ticket_id=t["ticket_id"], date=d.isoformat(), start=f"{s:%H:%M}", why=why)
    return {"date": d.isoformat(), "start": f"{s:%H:%M}", "end": f"{e:%H:%M}", "why": why}
