"""Build the technician ticket (English, ticket_schema.json) from the case file. Plain code, then schema-validated.

The summary is assembled from extracted facts and the machine record rather than written freely by the LLM,
so it cannot mention a machine, code or cause that is not in the case.
"""
import json
from functools import lru_cache

import jsonschema

from common.config import DATA_A

from .case import ITEM_LABELS, CaseFile, contract_on_record, machine_record, missing_items
from .data import Sender, site


@lru_cache(maxsize=1)
def schema() -> dict:
    return json.loads((DATA_A / "ticket_schema.json").read_text())


def summary_en(case: CaseFile, machine: dict | None) -> str:
    where = ""
    if machine:
        where = f"{machine['type']} {machine['serial']} ({machine['location_in_site']})"
    elif case.machine_type:
        where = f"{case.machine_type} (machine not identified)"
    else:
        where = "Equipment not identified"
    s = [f"{where}: {'; '.join(case.symptoms) if case.symptoms else 'fault not described yet'}."]
    if case.error_codes:
        s.append(f"Error codes reported: {', '.join(case.error_codes)}.")
    extra = [x for x in (f"started {case.since_when}" if case.since_when else "",
                         f"impact: {case.business_impact}" if case.business_impact else "") if x]
    if extra:
        s.append("Customer says " + "; ".join(extra) + ".")
    return " ".join(s)


def build(case: CaseFile, sender: Sender, status: str) -> dict:
    machine = machine_record(case)
    missing = [ITEM_LABELS[i] for i in missing_items(case, sender)]
    notes = list(case.notes)
    if not case.verified:
        notes.insert(0, "UNVERIFIED sender: call back to confirm identity before booking. "
                        f"Stated: {case.contact_name or '?'} / {case.company_stated or '?'} / {case.site_stated or '?'}.")
    elif case.site_id and (s := site(case.site_id)):
        notes.append(f"Site: {s['name']}, {s['area']}. Access: {s['access_notes'] or 'none recorded'}.")
    ticket = {
        "customer_id": case.customer_id if case.verified else None,
        "customer_verified": case.verified,
        "contact_name": case.contact_name,
        "contact_phone": case.phone,
        "site_id": case.site_id if case.verified else None,
        "machine_serial": case.machine_serial,
        "machine_match": case.machine_match,
        "machine_type": machine["type"] if machine else case.machine_type,
        "issue_summary_en": summary_en(case, machine),
        "symptoms": case.symptoms,
        "error_codes": case.error_codes,
        "urgency_suggested": case.urgency or "P3",
        "urgency_reason": case.urgency_reason or "Not assessed yet (no fault described).",
        "safety_concern": case.safety,
        "customer_language": case.language or "und",
        "customer_requested_time": case.requested_time,
        "contract_level_on_record": contract_on_record(case),
        "attachments": case.attachments,
        "original_messages": case.original_messages,
        "missing_info": missing,
        "duplicate_of": case.duplicate_of,
        "status": status,
        "dispatcher_confirmation_required": True,
        "notes_for_dispatcher": " ".join(notes),
    }
    jsonschema.validate(ticket, schema())  # a schema error is a bug in our code: fail loudly
    return ticket
