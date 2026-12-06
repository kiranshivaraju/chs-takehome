"""The only AI step in Part B: one LLM call per item, to judge the cause from a fixed list, suggest a link to a
nearby item, and write the work order. Code decided everything else already and then fact-checks the text:
every meter, gateway, number and AED amount the LLM writes must appear in the facts it was given; if not, the
reviewer gets a template work order instead, with the rejected text shown.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from common import config, llm, runlog
from common.llm import AIError

CAUSE_OPTIONS = {
    "gateway or data pipeline fault": "the device or software that collects and forwards readings is failing",
    "central chiller plant problem": "the building's central plant supplies chilled water that is too warm",
    "software or decoding error": "readings processed or decoded wrongly (impossible jumps, negative totals, identical offsets)",
    "meter replaced or reset": "a meter was swapped or its memory reset, so its totals restarted from zero",
    "meter not commissioned or wrongly configured": "set up wrongly or never activated (wrong mode, energy not calculated)",
    "temperature sensor fault": "a temperature sensor is broken, unplugged or misplaced",
    "meter calculator fault": "energy calculation fails although flow and temperatures look fine",
    "valve stuck open": "water flows with little or no temperature rise",
    "separate unrelated faults": "the meters have different problems that do not share one cause",
    "cannot tell from this data": "the data does not allow choosing between the likely causes",
    "no fault": "the readings are correct; nothing needs fixing on the meter",
}

SYSTEM = """You are the morning analyst for CHS, which bills apartments for chilled-water cooling using BTU meters.
You receive the facts about ONE problem item (a group of flagged meters, or one meter) prepared by our code.
Everything in the facts is correct and already decided: the money, the owner and the urgency are NOT yours to change.

Your jobs:
1. cause_judgement: choose the most likely cause, exactly one of the CAUSE OPTIONS below. Choose "cannot tell from this
   data" if the facts do not allow choosing. Give one sentence why, citing the facts.
2. shared: for items with more than one meter, do they most likely share one root cause? (true/false; null for one meter)
3. possible_link: the facts list nearby items (same gateway or floor, flagged within a few nights). Suggest one ONLY if
   the facts point to a specific shared cause: one device or step that would explain both (for example both started
   within 2 nights on the same gateway with impossible values, or both show the same unusual number). Being on the same
   floor, or having the same symptom, is NOT enough: similar faults often happen independently. Otherwise item_id null.
   Give the item_id and one sentence why. This is a suggestion for a human reviewer, not a decision.
4. work_order: write it for the owner given in the facts, in plain English a site technician or developer understands:
   what to check, where (building, floor, meter IDs), why it matters, how urgent.
   Use ONLY meter IDs, units, gateways, numbers, dates and AED amounts that appear in the facts. Copy amounts exactly;
   do not round or recalculate. Do not promise dates, costs or outcomes.
   If the money direction is "unaffected", do not describe a mismatch, loss or over-billing: say the bill is not
   affected (or that the reading is consistent, if the facts say so) and what still needs checking.
   Include every entry in extra_problems in what_to_check; when its owner differs from the work order's owner, name
   that team. If also_owner is set, say what that team must check.
   Write every AED amount with two decimals and thousands commas, e.g. AED 10,063.70.
   If credit_if_billed_aed is negative, why_it_matters must start with: "Hold this bill: billed as-is, the resident gets a
   credit of AED <the amount without its minus sign>."

CAUSE OPTIONS:
""" + "\n".join(f"- {k}: {v}" for k, v in CAUSE_OPTIONS.items()) + "\n\nReturn JSON only, in the given schema."

S = llm.STR_OR_NULL
SCHEMA = llm.schema(
    ["cause_judgement", "shared", "possible_link", "work_order"],
    cause_judgement=llm.schema(["cause", "why"], cause={"enum": list(CAUSE_OPTIONS)}, why={"type": "string"}),
    shared={"type": ["boolean", "null"]},
    possible_link=llm.schema(["item_id", "why"], item_id=S, why=S),   # item_id null = no link
    work_order=llm.schema(["to", "title", "what_to_check", "where", "why_it_matters", "urgency"],
                          to={"type": "string"}, title={"type": "string"}, what_to_check={"type": "string"},
                          where={"type": "string"}, why_it_matters={"type": "string"}, urgency={"type": "string"}),
)

# what the fact-check looks for in the LLM's text
# Any identifier-looking token, whatever a night's naming scheme: letters then a hyphen and a digit somewhere after
# (MTR-C1008, GW-C11, C-R01, TWR2-1203), or letters directly followed by 3+ digits (M000123). Bare numbers are checked
# by the number rule instead.
ID_PATTERNS = [r"\b[A-Z][A-Z0-9]*-[A-Z0-9-]*\d[A-Z0-9]*\b", r"\b[A-Z]{1,4}\d{3,}\b"]
NUMBER = re.compile(r"(?<![A-Z\-\d.,])\d[\d,]*(?:\.\d+)?")
SMALL_INT_OK = 12      # counts and small numbers ("3 meters", "floor 4") are allowed without appearing literally


def _canon(n: str) -> str:
    """'7,623.70' -> '7623.7', '12.00' -> '12': compare numbers by value, not by how they are written."""
    n = n.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def _numbers(text: str) -> set[str]:
    return {_canon(n) for n in NUMBER.findall(text)}


def _ids(text: str) -> set[str]:
    return {m for p in ID_PATTERNS for m in re.findall(p, text)}


def fact_check(output: dict, facts: dict) -> list[str]:
    """Problems with the LLM's text: meters, gateways or numbers that are not in the facts. Empty list = clean."""
    source = json.dumps(facts, ensure_ascii=False, default=str)
    allowed_ids = _ids(source)
    allowed_numbers = _numbers(source) | {_canon(n) for n in re.findall(r"\d+(?:\.\d+)?", source)}  # incl. dates, negatives
    text = " ".join([output["cause_judgement"]["why"], *[str(v) for v in output["work_order"].values()],
                     (output.get("possible_link") or {}).get("why", "")])
    problems = [f"mentions {i}, not in the facts" for i in sorted(_ids(text) - allowed_ids)]
    for n in sorted(_numbers(text) - allowed_numbers):
        if not (n.isdigit() and int(n) <= SMALL_INT_OK):
            problems.append(f"uses the number {n}, not in the facts")
    return problems


def template(facts: dict) -> dict:
    """The work order code writes on its own: used whenever the LLM's text cannot be used."""
    where = "; ".join(f"{m['unit']} (floor {m['floor']}, {m['gateway']}, {m['meter_id']})" for m in facts["meters"])
    money = facts["money"]
    status = "; ".join(money["status"]) if isinstance(money["status"], list) else money["status"]
    why = (f"{money['direction'].capitalize()}: AED {money['aed_per_night']:,.2f} a night, AED {money['aed_so_far']:,.2f} so far ({status})."
           if money["direction"] not in ("unaffected",) else (money.get("revenue_note") or "No effect on the bill."))
    credit = facts.get("credit_if_billed_aed") or 0
    if credit < 0:   # a running total went down: the bill must be held, whatever the item's own AED
        hold = f"Hold this bill: billed as-is, the resident gets a credit of AED {abs(credit):,.2f}."
        why = hold if money["direction"] == "unaffected" else f"{hold} {why}"
    extra = " ".join(f"Also {p['unit']} ({p['rule']}): {p['cause']}; {p['owner']}: {p['check']}" for p in facts.get("extra_problems", []))
    return {"to": facts["owner"] + (f" (and {facts['also_owner']})" if facts.get("also_owner") else ""),
            "title": f"{facts['building']}: {facts['table_cause']}",
            "what_to_check": " ".join(x for x in (facts["check"], extra) if x), "where": f"{facts['building']}: {where}",
            "why_it_matters": why, "urgency": facts["urgency"]}


def write(facts: dict) -> dict:
    """{'work_order', 'ai': {...} or None, 'source': 'ai' | 'template', 'rejected': [...]}"""
    try:
        out = llm.chat_json([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": json.dumps(facts, ensure_ascii=False, default=str)}],
                            model=config.CHAT_MODEL, purpose="partb_item", max_tokens=1400, schema=SCHEMA)
    except AIError as e:
        runlog.event("partb_ai_unavailable", item=facts["item_id"], error=str(e))
        return {"work_order": template(facts), "ai": None, "source": "template", "rejected": [f"AI unavailable: {e}"]}
    out["work_order"]["to"], out["work_order"]["urgency"] = facts["owner"], facts["urgency"]   # code's values win
    nearby = {n["item_id"] for n in facts["nearby_items"]}
    link = out.get("possible_link") or {}
    out["possible_link"] = link if link.get("item_id") in nearby else None   # only items we actually listed
    problems = fact_check(out, facts)
    runlog.event("partb_item_written", item=facts["item_id"], cause=out["cause_judgement"]["cause"], problems=problems)
    if problems:
        return {"work_order": template(facts), "ai": out, "source": "template", "rejected": problems}
    return {"work_order": out["work_order"], "ai": out, "source": "ai", "rejected": []}


def write_all(all_facts: list[dict], workers: int = 4) -> list[dict]:
    """Items are independent, so they are written in parallel (a few seconds each)."""
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(copy_context().run, write, f) for f in all_facts]
        return [f.result() for f in futures]
