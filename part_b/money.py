"""AED at risk, per meter and per item. Plain code: the LLM never does arithmetic.

For each meter: estimate what it really used with the first usable method in its rule's order, compare with what
it recorded, and count the faulty nights. Methods use only the parts of the meter that still work:
  P physics      1.163 x water x measured temperature rise   (high confidence)
  W water        water x 2.326 kWh per m3 (tariff file)       (medium-low)
  H own history  average of up to 7 good nights before the fault (medium); stale (last good night > 7 days ago)
                 or implausible (< half or > double typical) -> typical instead
  T typical      typical_kwh_per_night from meters.csv         (low)
"""
from dataclasses import dataclass, field
from datetime import date, timedelta

from .data import Meter, Night
from .faults import fault_start, good_nights, real_problems
from .grouping import Item

ORDER = {"R1": "HT", "R2": "HT", "R3": "HT", "E1": "PHWT", "E2": "PHWT", "E3": "WHT", "E4": "WHT", "E5": "HT",
         "T1": "HWT", "T2": "HWT", "T3": "HT", "F1": "HT", "F2": "", "U1": "PHT", "U2": "HT"}
STATUS = {"High": "bill held or estimated (cash delayed)", "Medium": "billed as recorded unless checked",
          "Low": "no bill effect"}
UNAFFECTED_BAND = 0.20       # healthy meters vary 5-11% night to night
HISTORY_NIGHTS, HISTORY_MIN, STALE_DAYS = 7, 3, 7


@dataclass
class MeterMoney:
    meter_id: str
    unit: str
    rule: str
    method: str
    confidence: str
    estimate_kwh: float | None
    recorded_kwh: float | None
    aed_per_night: float          # + = bill too low (CHS loses), - = bill too high (resident over-billed)
    nights: int
    nights_text: str              # e.g. "6" or "at least 23"
    aed_total: float
    direction: str                # too low | too high | unaffected
    status: str
    fault_since: date | None
    notes: list = field(default_factory=list)
    revenue_drop_aed: float = 0.0  # building-wide plant problem: less revenue a night, not a billing error
    credit_if_billed_aed: float = 0.0  # running total went down: the credit the resident gets if billed as-is (negative)
    severity: str = ""

    @property
    def kind(self) -> str:
        """billed (Medium: the error reaches the bill unless checked) | held (High: bill held or estimated, cash delayed)
        | delayed (U2: catches up on the next fresh reading) | none"""
        if self.direction == "unaffected":
            return "none"
        if self.rule == "U2":
            return "delayed"
        return "held" if self.status.startswith("bill held") else "billed"


def _estimate(m: Meter, method: str, normal, bad, tonight: date):
    if method == "P":
        ok = [u for u in bad if u.m3 > 0 and 4 <= u.supply <= 40 and 4 <= u.ret <= 40 and 1.0 <= u.rise <= 6]
        if bad and len(ok) == len(bad):
            return (sum(m.conversion * u.m3 * u.rise for u in ok) / len(ok),
                    f"physics: {m.conversion} x water x temperature rise", "high")
    if method == "W":
        if bad and all(u.m3 > 0 for u in bad):
            return sum(u.m3 * m.kwh_per_m3 for u in bad) / len(bad), f"water x {m.kwh_per_m3} kWh per m3", "medium-low"
    if method == "H":
        recent = normal[-HISTORY_NIGHTS:]
        if len(recent) < HISTORY_MIN:
            return None
        if (tonight - recent[-1].night).days > STALE_DAYS:
            return m.typical, f"typical (last good night {recent[-1].night:%d %b} is over {STALE_DAYS} days old)", "low"
        avg = sum(u.kwh / u.gap for u in recent) / len(recent)
        if not 0.5 * m.typical <= avg <= 2 * m.typical:
            return m.typical, f"typical (own history {avg:.1f} kWh is implausible against typical)", "low"
        return avg, f"own history: average of {len(recent)} good nights before the fault", "medium"
    if method == "T":
        return m.typical, "typical nightly use (meters.csv)", "low"
    return None


def for_meter(m: Meter, item: Item, night: Night) -> MeterMoney:
    """Money for each separate problem on the meter; the biggest one is the meter's money (and its start date).
    Severity is not money: a cheap High flag must not hide a costly Medium fault on the same meter."""
    results = [_for_rule(m, r, item, night) for r in sorted(real_problems(m) | (m.rules & {"R1", "R2", "R3"}))]
    best = max(results, key=lambda x: (abs(x.aed_total), abs(x.aed_per_night), x.rule == m.main_rule))
    # the "hold before billing" credit comes from any running-total flag on the meter, whichever rule wins the money
    best.credit_if_billed_aed = min((x.credit_if_billed_aed for x in results), default=0.0)
    others = [x for x in results if x is not best and x.direction != "unaffected"]
    for x in others:
        best.notes.append(f"also {x.rule}: AED {x.aed_per_night:.2f} a night by itself (not added: the same night's bill)")
    return best


def _for_rule(m: Meter, rule: str, item: Item, night: Night) -> MeterMoney:
    tariff = night.tariff_per_kwh
    flag = next(f for f in m.flags if f["rule"] == rule)
    sev = flag["severity"]
    base = dict(meter_id=m.meter_id, unit=m.unit, rule=rule, status=STATUS.get(sev, sev))

    no_money = None
    if not m.uses:
        no_money = "no readings for this meter: its money cannot be estimated (cannot tell from this data)"
    elif rule == "F2":
        no_money = "no bill effect (CHS: Low); water flows without picking up heat, usually a valve stuck open"
    elif item.kind == "catch_up":
        no_money = "no bill effect: tonight's reading covers the missed nights, so the bill is correct"
    elif rule == "T3" and item.kind == "building_wide":
        no_money = "no bill error: the meter is right, the water really is warm"
    if no_money:
        mm = MeterMoney(**base, method="none", confidence="-", estimate_kwh=None, recorded_kwh=None, aed_per_night=0.0,
                        nights=0, nights_text="-", aed_total=0.0, direction="unaffected", fault_since=None, notes=[no_money],
                        severity=sev)
        if rule == "T3" and item.kind == "building_wide":   # not a billing error, but money still matters
            start, _ = fault_start(m, "T3")
            normal = good_nights(m, start)[-HISTORY_NIGHTS:]
            bad = [u for u in m.uses if u.night >= start]
            if len(normal) >= HISTORY_MIN and bad:
                drop = sum(u.kwh / u.gap for u in normal) / len(normal) - sum(u.kwh / u.gap for u in bad) / len(bad)
                mm.notes.append(f"usage down {drop:.1f} kWh a night since {start:%d %b}: about AED {drop * tariff:.2f} a night "
                                "less revenue, and less cooling for the resident")
                mm.fault_since = start
                mm.revenue_drop_aed = round(drop * tariff, 2)
        return mm

    start, how = fault_start(m, rule)
    normal = good_nights(m, start)
    if rule == "U1":
        bad = [u for u in m.uses if u.night == night.night]
    else:
        bad = [u for u in m.uses if u.night >= start]
    if rule not in ("R1", "R2", "R3"):
        # a night with negative use is a running-total fault (R1-R3, handled as a credit); it must not drag down
        # another rule's recorded average and inflate its money
        bad = [u for u in bad if u.kwh >= 0]
    got = None
    for method in ORDER.get(rule, "HT"):
        got = _estimate(m, method, normal, bad, night.night)
        if got:
            break
    est, method, conf = got or (m.typical, "typical nightly use (meters.csv)", "low")
    recorded = sum(u.kwh / u.gap for u in bad) / len(bad) if bad else 0.0
    notes, credit = [], 0.0
    if rule in ("R1", "R2", "R3"):
        credit = round(recorded * tariff, 2) if recorded < 0 else 0.0
        notes.append(f"if billed as-is: {recorded:+.1f} kWh (AED {recorded * tariff:+.2f}), a credit to the resident; "
                     "make sure this bill is held")
        recorded = 0.0  # tonight's use cannot be billed until the totals are corrected; the negative is a warning, not money
    if rule == "U1":
        nights, nights_text = 1, "1"
    elif how == "older than our data":
        nights = max(int(flag["nights_in_a_row"]), (night.night - start).days + 1)
        nights_text = f"at least {nights}"
        first = m.uses[0].night - timedelta(days=m.uses[0].gap)   # this meter's own first reading
        if (first - m.installed).days <= 1:
            notes.append(f"faulty since it was installed ({m.installed:%d %b})")
        else:
            notes.append(f"already faulty on this meter's first reading in our data ({first:%d %b}); "
                         f"earlier nights assumed similar ({flag['nights_in_a_row']} nights in a row per the flag file)")
    else:
        nights = (night.night - start).days + 1
        nights_text = str(nights)
    flagged = min(date.fromisoformat(f["first_flagged_night"]) for f in m.flags if f["rule"] == rule)
    if how == "readings" and start != flagged:
        notes.append(f"readings show the fault from {start:%d %b}; it was first flagged {flagged:%d %b}")
    diff = est - recorded
    direction = "unaffected" if abs(diff) <= UNAFFECTED_BAND * est else ("too low" if diff > 0 else "too high")
    per_night = 0.0 if direction == "unaffected" else round(diff * tariff, 2)
    if rule == "U2" and direction == "too low":
        notes.append("delayed, not lost: the meter keeps counting, so the next fresh reading catches up "
                     "(lost only if these nights are billed as 0)")
    if rule == "U1" and direction == "too high":
        notes.append("could be real heavy use or a meter error; check before billing")
    if rule == "U1" and direction == "unaffected" and method.startswith("physics"):
        notes.append("the reading matches the water used and its temperature rise, so the meter measured what really flowed: "
                     "bill likely correct; was the use real, or a leak or a valve left open?")
    return MeterMoney(**base, method=method, confidence=conf, estimate_kwh=round(est, 1), recorded_kwh=round(recorded, 1),
                      aed_per_night=per_night, nights=nights, nights_text=nights_text, aed_total=round(per_night * nights, 2),
                      direction=direction, fault_since=start, notes=notes, credit_if_billed_aed=credit, severity=sev)


@dataclass
class ItemMoney:
    aed_per_night: float
    aed_total: float
    direction: str             # too low | too high | mixed | unaffected
    meters: list               # MeterMoney
    revenue_note: str = ""     # building-wide plant problem: not a bill error, but less revenue

    def by_kind(self) -> dict:
        """{(direction, kind): [per night, so far]} so the headline can say lost vs held vs delayed."""
        out = {}
        for x in self.meters:
            if x.kind != "none":
                v = out.setdefault(f"{x.direction}|{x.kind}", [0.0, 0.0])
                v[0] += x.aed_per_night
                v[1] += x.aed_total
        return out


def for_item(item: Item, night: Night) -> ItemMoney:
    ms = [for_meter(night.meters[mid], item, night) for mid in item.meters]
    dirs = {x.direction for x in ms} - {"unaffected"}
    direction = dirs.pop() if len(dirs) == 1 else ("mixed" if dirs else "unaffected")
    revenue = ""
    drops = [x for x in ms if x.revenue_drop_aed]
    if drops:
        revenue = (f"not a billing error; about AED {sum(x.revenue_drop_aed for x in drops):.2f} a night less revenue across "
                   f"{len(drops)} meters while the problem lasts")
    return ItemMoney(round(sum(x.aed_per_night for x in ms), 2), round(sum(x.aed_total for x in ms), 2), direction, ms, revenue)
