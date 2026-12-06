"""What each fault looks like in the readings, when it started, and which extra rules a main fault explains.

Shared by grouping (does a meter fit its group's story?), money (which nights are faulty, which were normal)
and the work orders (which extra problems need their own line).
"""
from datetime import date

from .data import EXPLAINS, Meter, NightUse  # noqa: F401  (EXPLAINS re-exported)

# Rules with a clear signature in a night's numbers (u = one night's use, m = the meter, which carries the night's
# typical kWh per m3 from the tariff file). Others fall back to the flag's own first night.
SIGNATURE = {
    "E1": lambda u, m: u.kwh == 0 and u.m3 > 0,
    "E2": lambda u, m: u.kwh == 0 and u.m3 > 0,
    "E3": lambda u, m: u.m3 > 0 and 0 <= u.kwh / u.m3 < m.kwh_per_m3 / 8,   # a negative night is R1-R3's fault, not E3's
    "E4": lambda u, m: u.m3 > 0 and u.kwh / u.m3 > m.kwh_per_m3 * 3,
    "U2": lambda u, m: u.frozen,
    "T2": lambda u, m: u.ret < u.supply,
    "T3": lambda u, m: u.supply > 15,
    "R1": lambda u, m: u.kwh < 0,
    "R2": lambda u, m: u.kwh < 0,
    "R3": lambda u, m: u.kwh < 0,
}

def fault_start(m: Meter, rule: str | None = None) -> tuple[date, str]:
    """(first faulty night, how we know). Walks back from tonight while the readings show the rule's signature.
    'older than our data' means the fault was already there on the first night we can see."""
    rule = rule or m.main_rule
    flagged = min(date.fromisoformat(f["first_flagged_night"]) for f in m.flags if f["rule"] == rule)
    sig = SIGNATURE.get(rule)
    if not sig or not m.uses:
        return flagged, "flag date"
    start = None
    for u in reversed(m.uses):
        if rule not in ("R1", "R2", "R3") and u.kwh < 0:
            continue  # a negative night belongs to a running-total fault; it neither shows nor interrupts this rule
        if sig(u, m):
            start = u.night
        else:
            break
    if start is None:
        return flagged, "flag date"
    if start == m.uses[0].night:
        return min(start, flagged), "older than our data"
    return start, "readings"


def good_nights(m: Meter, start: date) -> list[NightUse]:
    """Normal nights before the fault started (positive use, oldest first)."""
    return [u for u in m.uses if u.night < start and u.kwh > 0]


def unexplained(m: Meter) -> set[str]:
    """Rules on this meter that its main fault does not explain: a second problem needing its own line."""
    return m.rules - {m.main_rule} - EXPLAINS.get(m.main_rule, set())


def real_problems(m: Meter) -> set[str]:
    """The meter's main rule plus every rule it does not explain: each is a separate problem that may carry money."""
    return {m.main_rule} | unexplained(m)
