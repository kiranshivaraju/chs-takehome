"""Group flagged meters by probable root cause. Plain code: repeatable, testable, every group says why it exists.

Every check runs on ALL meters and proposes candidate groups (as CHS's own rule engine checks every rule on every
meter). Then each meter goes to the highest-priority candidate that contains it; the other candidates it matched
are kept as "also seen as" evidence. Finally each group's meters are checked against the group's story, and any
meter that does not fit is taken out and handled on its own.

Thresholds were tested on the sample night (see eval/grouping_compare.py):
  START_WINDOW 2 nights (1 split a real batch, 3+ paired two unrelated valves), INSTALL 7 days, batch of 3+,
  building-wide = more than 10% of the building's meters (CHS's own call-out) on at least half its floors.
"""
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

from .data import Meter, Night
from .faults import SIGNATURE, fault_start

START_WINDOW = 2
INSTALL_WINDOW = 7
MIN_BATCH = 3
BUILDING_SHARE = 0.10
COMMISSION_DAYS = 2
MIN_RISE_C = 1.0
NEARBY_NIGHTS = 3
# A gateway only carries data, so sharing one is evidence only for faults in the data: frozen, garbled or impossible
# readings. A stuck valve (F2) or a backwards flow sensor (F1) cannot be caused by a gateway.
GATEWAY_RULES = {"U2", "R1", "R3"}  # not T1: a gateway can garble data, but it cannot break a temperature sensor

PRIORITY = ["catch_up", "identical_drop", "never_commissioned", "building_wide", "install_batch", "gateway"]
MIN_SIZE = {"catch_up": 1, "identical_drop": 2, "never_commissioned": 1, "building_wide": 2, "install_batch": MIN_BATCH,
            "gateway": 2, "single": 1}
LABEL = {"catch_up": "catch-up after missed nights", "identical_drop": "identical drop", "never_commissioned": "never commissioned",
         "building_wide": "building-wide", "install_batch": "install batch", "gateway": "same gateway", "single": "single meter",
         "second_problem": "second problem (other team)"}


@dataclass
class Item:
    item_id: str
    kind: str                 # one of PRIORITY, or "single"
    building: str             # a building id, or "several"
    rule: str                 # the shared main rule (for a single: its main rule)
    meters: list              # meter ids
    evidence: list = field(default_factory=list)
    also_seen: list = field(default_factory=list)
    removed: list = field(default_factory=list)   # (meter id, reason) taken out by the story check
    nearby: list = field(default_factory=list)    # other item ids on the same gateway or floor, flagged close in time
    parent: str = ""                              # for a second problem: the item it was found with


@dataclass
class Candidate:
    kind: str
    key: str
    meters: list
    evidence: list


def _span(dates) -> int:
    dates = list(dates)
    return (max(dates) - min(dates)).days if dates else 0


def _start(m: Meter) -> date:
    return fault_start(m)[0]


def _largest(ms: list[Meter], limits) -> list[Meter]:
    """The largest subset of meters within every (key, window) limit. Meters are few (tens), so try each window."""
    if not limits or not ms:
        return list(ms)
    (key, window), rest = limits[0], limits[1:]
    s = sorted(ms, key=key)
    best: list[Meter] = []
    for i, first in enumerate(s):
        inside = [x for x in s[i:] if (key(x) - key(first)).days <= window]
        cand = _largest(inside, rest)
        if len(cand) > len(best):
            best = cand
    return best


def _clusters(ms: list[Meter], order, limits, min_size: int) -> list[list[Meter]]:
    """Take the largest set that fits all windows, then the largest of what is left, and so on. One outlying meter is
    left out on its own instead of splitting a real batch into pieces too small to count."""
    left, out = sorted(ms, key=order), []
    while len(left) >= min_size:
        best = _largest(left, limits)
        if len(best) < min_size:
            break
        out.append(sorted(best, key=order))
        left = [m for m in left if m not in best]
    return out


# ---------- the checks (each sees every meter) ----------

def catch_up(night: Night) -> list[Candidate]:
    hits = []
    for m in night.meters.values():
        tonight = m.uses[-1] if m.uses else None
        if m.main_rule == "U1" and tonight and tonight.night == night.night and tonight.gap > 1:
            hits.append((m, tonight.gap - 1))
    if not hits:
        return []
    def missed(m):
        last = m.uses[-1]
        return tuple(last.night - timedelta(days=k) for k in range(last.gap - 1, 0, -1))
    ev = [f"{m.unit}: not read on {', '.join(f'{d:%d %b}' for d in missed(m))}; tonight's reading covers {n + 1} nights"
          for m, n in hits]
    if len(hits) > 1 and len({missed(m) for m, _ in hits}) == 1 and len({m.building for m, _ in hits}) > 1:
        ev.append(f"all {len(hits)} missed the same nights, in {len({m.building for m, _ in hits})} different buildings: "
                  "likely one gap in central data collection")
    return [Candidate("catch_up", "all", [m.meter_id for m, _ in hits], ev)]


def identical_drop(night: Night) -> list[Candidate]:
    by_drop = defaultdict(list)
    for m in night.meters.values():
        if "R1" in m.rules and "R2" not in m.rules and m.uses and m.uses[-1].kwh < 0:
            by_drop[round(-m.uses[-1].kwh, 1)].append(m)
    return [Candidate("identical_drop", f"{drop}", [m.meter_id for m in ms],
                      [f"running total went down by exactly {drop} kWh on {night.night:%d %b} on {len(ms)} meters "
                       f"({', '.join(m.unit for m in ms)}) on different floors/gateways"])
            for drop, ms in by_drop.items() if len(ms) > 1]


def never_commissioned(night: Night) -> list[Candidate]:
    by_b = defaultdict(list)
    for m in night.meters.values():
        if (m.first_flagged - m.installed).days > COMMISSION_DAYS:
            continue
        since = [u for u in m.uses if u.night > m.installed]
        if since and all(u.kwh == 0 for u in since) and all(u.m3 > 0 and u.rise >= MIN_RISE_C for u in since):
            by_b[m.building].append(m)
    return [Candidate("never_commissioned", b, [m.meter_id for m in ms],
                      [f"{m.unit}: installed {m.installed:%d %b}, failing from {m.first_flagged:%d %b}; 0 kWh every night since "
                       f"while water flows and returns {min(u.rise for u in m.uses if u.night > m.installed):.1f}-"
                       f"{max(u.rise for u in m.uses if u.night > m.installed):.1f} C warmer" for m in ms])
            for b, ms in by_b.items()]


def building_wide(night: Night) -> list[Candidate]:
    by = defaultdict(list)
    for m in night.meters.values():
        by[(m.building, m.main_rule)].append(m)
    out = []
    for (b, rule), ms in by.items():
        info = night.buildings.get(b)
        if not info or len(ms) < 2:
            continue
        share = len(ms) / int(info["meters_checked"])
        floors = {m.floor for m in ms}
        if share > BUILDING_SHARE and len(floors) >= int(info["floors"]) / 2:
            ev = [f"{len(ms)} of {info['meters_checked']} meters ({share:.0%}) broke {rule}, on {len(floors)} of {info['floors']} floors "
                  f"and {len({m.gateway for m in ms})} gateways"]
            if any(c["building_id"] == b and c["rule"] == rule for c in night.callouts):
                ev.append("matches the existing dashboard call-out for this building and rule")
            out.append(Candidate("building_wide", f"{b} {rule}", [m.meter_id for m in ms], ev))
    return out


def install_batch(night: Night) -> list[Candidate]:
    by = defaultdict(list)
    for m in night.meters.values():
        by[(m.building, m.main_rule)].append(m)
    out = []
    for (b, rule), ms in by.items():
        for c in _clusters(ms, lambda m: m.installed, [(lambda m: m.installed, INSTALL_WINDOW), (_start, START_WINDOW)], MIN_BATCH):
            out.append(Candidate("install_batch", f"{b} {rule} {c[0].installed:%Y%m%d}", [m.meter_id for m in c],
                                 [f"{len(c)} meters with {rule}, all installed {min(m.installed for m in c):%d %b %Y} to "
                                  f"{max(m.installed for m in c):%d %b %Y}, fault starting {min(_start(m) for m in c):%d %b} to "
                                  f"{max(_start(m) for m in c):%d %b}, on gateways {', '.join(sorted({m.gateway for m in c}))}"]))
    return out


def gateway(night: Night) -> list[Candidate]:
    by = defaultdict(list)
    for m in night.meters.values():
        if m.main_rule in GATEWAY_RULES:
            by[(m.building, m.gateway, m.main_rule)].append(m)
    out = []
    for (b, g, rule), ms in by.items():
        for c in _clusters(ms, _start, [(_start, START_WINDOW)], 2):
            out.append(Candidate("gateway", f"{b} {g} {rule} {_start(c[0]):%Y%m%d}", [m.meter_id for m in c],
                                 [f"{len(c)} meters behind {g} with {rule}, fault starting {min(_start(m) for m in c):%d %b} to "
                                  f"{max(_start(m) for m in c):%d %b}"]))
    return out


CHECKS = {"catch_up": catch_up, "identical_drop": identical_drop, "never_commissioned": never_commissioned,
          "building_wide": building_wide, "install_batch": install_batch, "gateway": gateway}


# ---------- story check: does each meter fit its group's explanation? ----------

def fits(kind: str, m: Meter, members: list[Meter], night: Night) -> str | None:
    """None if the meter fits; otherwise the reason it does not."""
    if kind in ("gateway", "install_batch"):
        median = statistics.median_low(_start(x) for x in members)
        if abs((_start(m) - median).days) > START_WINDOW:
            return f"its fault started {_start(m):%d %b}, not with the others (around {median:%d %b})"
    if kind == "building_wide":
        sig = SIGNATURE.get(m.main_rule)
        if sig and m.uses and not sig(m.uses[-1], m):
            return f"its readings tonight do not show {m.main_rule}"
    return None


# ---------- run all checks, resolve, verify ----------

def group(night: Night) -> list[Item]:
    candidates = [(kind, c) for kind in PRIORITY for c in CHECKS[kind](night)]
    rejected: dict[tuple, str] = {}   # (meter, kind, key) -> why the meter does not belong to that candidate
    for _ in range(10):               # repeat until stable: a meter refused by one group is offered to its next match
        won, members = {}, defaultdict(list)
        for kind, c in candidates:                    # already in priority order
            for mid in c.meters:
                if mid not in won and (mid, kind, c.key) not in rejected:
                    won[mid] = (kind, c.key)
                    members[(kind, c.key)].append(mid)
        items, changed = [], False
        for kind, c in candidates:
            mids = members.get((kind, c.key), [])
            if not mids:
                continue
            ms = [night.meters[x] for x in mids]
            for m in list(ms):
                reason = fits(kind, m, ms, night)
                if reason:
                    rejected[(m.meter_id, kind, c.key)] = reason
                    ms.remove(m)
                    changed = True
            if len(ms) < MIN_SIZE[kind]:
                for m in ms:
                    rejected[(m.meter_id, kind, c.key)] = "group too small after the check"
                changed = changed or bool(ms)
                continue
            also = sorted({f"{LABEL[k2]} {c2.key}" for k2, c2 in candidates if (k2, c2.key) != (kind, c.key)
                           and set(c2.meters) & {m.meter_id for m in ms}})
            removed = [(mid, why) for (mid, k, key), why in rejected.items() if (k, key) == (kind, c.key)]
            rule = ms[0].main_rule if len({m.main_rule for m in ms}) == 1 else "mixed"
            buildings = {m.building for m in ms}
            stable_id = "G-" + "-".join(f"{kind} {c.key}".replace(".", "_").split())  # same group, same id on every re-run
            items.append(Item(stable_id, kind, buildings.pop() if len(buildings) == 1 else "several", rule,
                              [m.meter_id for m in ms], c.evidence, also, removed))
        if not changed:
            break
    grouped = {mid for it in items for mid in it.meters}
    for m in sorted(night.meters.values(), key=lambda m: (m.building, m.floor, m.unit)):
        if m.meter_id not in grouped:
            items.append(Item(f"S-{m.unit}", "single", m.building, m.main_rule, [m.meter_id]))
    _link_nearby(items, night)
    return items


def _link_nearby(items: list[Item], night: Night) -> None:
    """Other items sharing a gateway or a floor with this one, with faults starting within a few nights."""
    where = {}
    for it in items:
        ms = [night.meters[x] for x in it.meters]
        where[it.item_id] = ({m.gateway for m in ms}, {(m.building, m.floor) for m in ms}, {_start(m) for m in ms})
    for it in items:
        gws, floors, starts = where[it.item_id]
        for other in items:
            if other is it:
                continue
            g2, f2, s2 = where[other.item_id]
            if (gws & g2 or floors & f2) and min(abs((a - b).days) for a in starts for b in s2) <= NEARBY_NIGHTS:
                it.nearby.append(other.item_id)
