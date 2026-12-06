"""The case file: everything learned so far in one conversation, plus the plain-code rules on top of it.

The LLM only extracts facts (understand.py). This module decides, in code:
  - which machine it is (the ladder, only within the sender's own sites)
  - what is still missing (the checklist) and what to ask next
"""
from dataclasses import asdict, dataclass, field

from . import data
from .data import Sender

@dataclass
class CaseFile:
    phone: str
    customer_id: str | None = None
    verified: bool = False
    contact_name: str | None = None        # from the record (verified) or as stated (unverified)
    company_stated: str | None = None
    site_id: str | None = None
    site_stated: str | None = None
    languages: list = field(default_factory=list)   # detected per turn, latest last
    machine_serial: str | None = None
    machine_match: str = "unknown"
    machine_type: str | None = None
    machine_candidates: list = field(default_factory=list)
    symptoms: list = field(default_factory=list)
    error_codes: list = field(default_factory=list)
    since_when: str | None = None
    business_impact: str | None = None
    requested_time: str | None = None
    urgency: str | None = None
    urgency_reason: str = ""
    urgency_source: str = ""
    safety: bool = False
    safety_check_asked: bool = False
    escalation_sent: bool = False                   # safety / urgent message already sent once
    denied_serials: list = field(default_factory=list)  # machines the customer said it is not
    processed_ids: list = field(default_factory=list)   # inbox message ids already in this case
    unread: list = field(default_factory=list)          # messages that arrived during an AI outage, re-read on recovery
    duplicate_of: str | None = None
    attachments: list = field(default_factory=list)
    original_messages: list = field(default_factory=list)
    asked: dict = field(default_factory=dict)       # checklist item -> times asked
    last_asked: list = field(default_factory=list)  # items asked in the last bot message
    rounds: int = 0
    unclear_streak: int = 0
    notes: list = field(default_factory=list)       # for the dispatcher only
    ticket_id: str | None = None
    stage: str = "collecting"                       # collecting | submitted
    last_customer_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CaseFile":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def language(self) -> str | None:
        return self.languages[-1] if self.languages else None

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)


def new_case(sender: Sender) -> CaseFile:
    case = CaseFile(phone=sender.phone, verified=sender.verified)
    if sender.verified:
        case.customer_id = sender.customer_id
        case.contact_name = sender.contact["name"]
        if len(sender.site_ids) == 1:
            case.site_id = sender.site_ids[0]
    return case


def _add_unique(target: list, items) -> None:
    for item in items or []:
        if item and item not in target:
            target.append(item)


def merge_facts(case: CaseFile, facts: dict) -> None:
    """Fold one turn's extracted facts into the case. Later answers refine, never erase, earlier ones."""
    _add_unique(case.symptoms, facts.get("symptoms"))
    _add_unique(case.error_codes, [c.strip().upper() for c in facts.get("error_codes") or [] if c])
    for key in ("since_when", "business_impact"):
        if facts.get(key):
            setattr(case, key, facts[key])
    if facts.get("requested_time"):
        case.requested_time = facts["requested_time"]  # verbatim; a request, never a confirmed time
    if not case.verified:
        case.contact_name = facts.get("contact_name") or case.contact_name
        case.company_stated = facts.get("company") or case.company_stated
    case.site_stated = facts.get("site_or_location") or case.site_stated
    if facts.get("machine_description") and not case.machine_serial:
        case.machine_type = facts["machine_description"]


# ---------- machine resolution ----------

def _use_machine(case: CaseFile, machine: dict, match: str) -> None:
    case.machine_serial, case.machine_match, case.machine_type = machine["serial"], match, machine["type"]
    case.site_id = machine["site_id"]
    case.machine_candidates = []


def _check_serial(case: CaseFile, sender: Sender, serial: str, match: str) -> bool:
    """Accept a serial only if it is at one of the sender's own sites. Returns True if used."""
    machine = data.machine_by_serial(serial)
    if machine is None:
        case.note(f"Serial '{serial}' given by the customer is not in the machine register.")
        return False
    if sender.verified and machine["site_id"] in sender.site_ids:
        _use_machine(case, machine, match)
        return True
    owner = data.customer_for_site(machine["site_id"])
    if sender.verified:
        case.note(f"Serial '{serial}' belongs to another customer's record; not used, not revealed to the sender.")
    else:  # a serial is a hint for the dispatcher, never proof of identity
        case.note(f"Unverified sender gave serial {machine['serial']}, which is on the record of "
                  f"{owner['name'] if owner else 'unknown'} ({machine['site_id']}). Verify by call-back; nothing was revealed.")
    return False


def resolve_machine(case: CaseFile, sender: Sender, facts: dict, photo_serials: list[str]) -> None:
    if case.machine_match in ("confirmed_by_customer", "matched_from_photo"):
        return
    # 1. typed serial, 2. serial read from a photo
    for serial in facts.get("serials_mentioned") or []:
        if _check_serial(case, sender, serial, "confirmed_by_customer"):
            return
    for serial in photo_serials:
        if _check_serial(case, sender, serial, "matched_from_photo"):
            return
    if not sender.verified:
        return  # no record lookups for unverified senders
    own = {m["serial"]: m for m in data.machines_at(sender.site_ids)}
    # answer to "is it the X?" from last turn
    if case.machine_match == "inferred_needs_confirmation" and facts.get("machine_confirmed") is not None:
        if facts["machine_confirmed"]:
            case.machine_match = "confirmed_by_customer"
            return
        case.denied_serials.append(case.machine_serial)
        case.machine_candidates = [s for s in case.machine_candidates if s != case.machine_serial]
        case.machine_serial, case.machine_match = None, "unknown"
    own = {s: m for s, m in own.items() if s not in case.denied_serials}
    # 3. narrowed from the description to the customer's own machines
    picked = [s for s in facts.get("machine_candidates") or [] if s in own]
    if picked:
        case.machine_candidates = picked
    elif not case.machine_candidates and 1 <= len(own) <= 4:
        case.machine_candidates = list(own)  # verified sender: offering their own units by location is allowed
    if len(case.machine_candidates) == 1:
        chose = "machine_choice" in case.last_asked and len(picked) == 1
        _use_machine(case, own[case.machine_candidates[0]], "confirmed_by_customer" if chose else "inferred_needs_confirmation")
        case.machine_candidates = [case.machine_serial]


def machine_record(case: CaseFile) -> dict | None:
    return data.machine_by_serial(case.machine_serial) if case.machine_serial else None


# ---------- checklist ----------

ITEM_LABELS = {
    "identity": "caller name and company",
    "site": "site / location",
    "symptom": "description of the fault",
    "machine": "machine serial or nameplate photo",
    "machine_choice": "which of the customer's machines",
    "machine_confirm": "customer to confirm the inferred machine",
    "impact": "business impact / urgency",
}


def missing_items(case: CaseFile, sender: Sender) -> list[str]:
    """Required items still missing, most important first. Error code is optional and never listed."""
    items = []
    if not case.verified and not (case.contact_name and case.company_stated):
        items.append("identity")
    if not case.site_id and not case.site_stated:
        items.append("site")
    if not case.symptoms:
        items.append("symptom")
    if case.machine_match == "unknown":
        items.append("machine_choice" if len(case.machine_candidates) > 1 else "machine")
    elif case.machine_match == "inferred_needs_confirmation":
        items.append("machine_confirm")
    machine = machine_record(case)
    if not (case.business_impact or case.urgency == "P1" or (machine and machine.get("business_critical"))):
        items.append("impact")
    return items


def contract_on_record(case: CaseFile) -> str | None:
    machine = machine_record(case)
    if not (case.verified and machine and machine.get("contract_id")):
        return None
    return machine["contract_id"]
