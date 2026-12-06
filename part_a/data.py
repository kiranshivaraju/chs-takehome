"""Plain-code lookups over the supplied files: who is writing, which machine, any open ticket.

No AI here. These answers decide verification and what may be revealed, so they must be exact.
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from common.config import DATA_A


@lru_cache(maxsize=1)
def _load() -> dict:
    return {
        "customers": json.loads((DATA_A / "customers.json").read_text())["customers"],
        "machines": json.loads((DATA_A / "machines.json").read_text())["machines"],
        "contracts": json.loads((DATA_A / "machines.json").read_text())["contracts"],
        "open_tickets": json.loads((DATA_A / "open_tickets.json").read_text())["tickets"],
    }


def normalise_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if digits.startswith("00"):
        digits = digits[2:]
    return "+" + digits if digits else ""


def normalise_serial(serial: str) -> str:
    """'cr md 6603', 'CR-MD-6603', 'cr_md_6603' all become 'CRMD6603' for matching."""
    return re.sub(r"[^A-Z0-9]", "", (serial or "").upper())


@dataclass(frozen=True)
class Sender:
    phone: str
    verified: bool
    customer: dict | None = None
    contact: dict | None = None

    @property
    def customer_id(self):
        return self.customer["customer_id"] if self.customer else None

    @property
    def site_ids(self) -> list[str]:
        return [s["site_id"] for s in self.customer["sites"]] if self.customer else []


def find_sender(phone: str) -> Sender:
    """Verified only if the number is an authorised contact (service_policy.md, Verification)."""
    p = normalise_phone(phone)
    for c in _load()["customers"]:
        for contact in c["contacts"]:
            if normalise_phone(contact["phone"]) == p and contact.get("authorised"):
                return Sender(p, True, c, contact)
    return Sender(p, False)


def machines_at(site_ids: list[str]) -> list[dict]:
    return [m for m in _load()["machines"] if m["site_id"] in site_ids]


def machine_by_serial(serial: str) -> dict | None:
    key = normalise_serial(serial)
    if not key:
        return None
    return next((m for m in _load()["machines"] if normalise_serial(m["serial"]) == key), None)


def customer_for_site(site_id: str) -> dict | None:
    return next((c for c in _load()["customers"] if site_id in [s["site_id"] for s in c["sites"]]), None)


def open_tickets_for(customer_id: str | None) -> list[dict]:
    if not customer_id:
        return []
    return [t for t in _load()["open_tickets"] if t["customer_id"] == customer_id]


def site(site_id: str) -> dict | None:
    for c in _load()["customers"]:
        for s in c["sites"]:
            if s["site_id"] == site_id:
                return s
    return None


def open_tickets_all() -> list[dict]:
    return list(_load()["open_tickets"])


def customer_by_id(customer_id: str) -> dict | None:
    return next((c for c in _load()["customers"] if c["customer_id"] == customer_id), None)


def contract(contract_id: str) -> dict | None:
    return _load()["contracts"].get(contract_id)
