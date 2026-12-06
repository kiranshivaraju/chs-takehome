"""Cause, confidence, owner and urgency for each item. Plain code from a fixed table, so no cause is invented.

The table's baseline comes from the brief's primer (usual cause and usual fixer per rule) and is made more specific
by the kind of group (a building-wide T3 is the plant, a gateway-wide U2 is the gateway). The LLM may suggest a
different cause or a link to a nearby item, shown next to this one for the reviewer; it never replaces it.
"""
from dataclasses import dataclass, field

from .data import Night
from .faults import real_problems
from .grouping import Item
from .money import ItemMoney

SITE, DEV, PLANT = "site team", "developer", "plant operator"

# rule -> (usual cause, owner, confidence, what to check). From the primer, in plain words.
PRIMER = {
    "R1": ("Running total went down: meter replaced, or the wrong register is being read", SITE, "medium",
           "Check whether the meter was replaced; if so, record the old and new readings. If not, the developer should check which register is read."),
    "R2": ("Running total reset to zero: meter replaced or its memory reset", SITE, "medium",
           "Record the old meter's final reading and the new meter's start reading so billing can continue correctly."),
    "R3": ("Negative running total: a software or decoding error (a real total cannot be negative)", DEV, "high",
           "Check how this meter's readings are decoded; correct the stored total."),
    "E1": ("No energy counted while water flows: temperature sensors missing, swapped or broken, or a calculator fault", SITE, "medium",
           "Check the temperature sensors and the meter's energy calculation."),
    "E2": ("Energy stopped counting recently while water flows: sensor or calculator fault", SITE, "medium",
           "Check the temperature sensors and the meter's energy calculation."),
    "E3": ("Far too little energy for the water used: sensors in the wrong place, or a bypass", SITE, "medium",
           "Check where the temperature sensors are fitted and whether water bypasses the meter."),
    "E4": ("Implausibly high energy for the water used: return sensor reads too warm, or a wrong meter setting", SITE, "medium",
           "Check the return temperature sensor and the meter settings. The resident is likely being over-billed."),
    "E5": ("Meter's power reading disagrees with its flow and temperatures: wrong meter configuration", SITE, "medium",
           "Check the meter configuration; the developer should check the settings sent to it."),
    "T1": ("Temperature sensor failed or disconnected (impossible reading)", SITE, "high",
           "Check and reconnect or replace the temperature sensor."),
    "T2": ("Return colder than supply: sensors swapped, or meter in heating mode", SITE, "medium",
           "Check sensor positions (supply vs return) and the meter's mode."),
    "T3": ("Supply too warm at one meter only: likely its supply sensor", SITE, "low",
           "Check the supply temperature sensor."),
    "F1": ("Water flowing backwards: flow sensor fitted the wrong way round", SITE, "medium",
           "Check the flow sensor's direction."),
    "F2": ("Water flows with no temperature rise: usually a valve stuck open; we cannot tell from this data whether the flat is "
           "occupied (if it is, the sensors may be hiding real use)", SITE, "cannot tell",
           "Check the valve and actuator; note whether the flat is occupied and being cooled."),
    "U1": ("Tonight is 4 or more times the usual use: real heavy use or a meter error", SITE, "low",
           "Check the meter before this night is billed."),
    "U2": ("All values identical to previous nights: software resending stored values, or the meter stopped updating", DEV, "medium",
           "Check whether fresh readings arrive from this meter; then the site team checks the meter."),
}


def primer(rule: str, m=None) -> tuple:
    """The primer's row for a rule; a rule code this tool does not know (a new rule on another night) is described by
    the flag's own message, at low confidence, rather than guessed."""
    if rule in PRIMER:
        return PRIMER[rule]
    msg = next((f["message"] for f in (m.flags if m else []) if f["rule"] == rule and f.get("message")), "")
    return (f"Rule {rule}{': ' + msg if msg else ''} (a rule this tool has no cause table for)", SITE, "low",
            "Check the meter against the flag's message.")


@dataclass
class Assessment:
    cause: str
    owner: str
    also_owner: str = ""
    confidence: str = "medium"
    confidence_note: str = ""
    check: str = ""
    urgency: str = "low"
    urgency_reason: str = ""
    extra_lines: list = field(default_factory=list)   # second problems on group members the group's cause does not explain


def _group_cause(item: Item, night: Night, money: ItemMoney) -> Assessment:
    ms = [night.meters[x] for x in item.meters]
    since = min((x.fault_since for x in money.meters if x.fault_since), default=night.night)
    if item.kind == "single" and item.rule == "U1" and money.direction == "unaffected":
        return Assessment("Reading consistent with the water used and its temperature rise: real heavy use, or a leak or a "
                          "valve left open; the bill is likely correct", SITE, "", "medium",
                          "the meter's energy matches the conversion constant x water x temperature rise for tonight",
                          "Confirm with the resident whether this use was real; if not, check for a leak or a valve left open.")
    if item.kind == "single":
        cause, owner, conf, check = primer(item.rule, ms[0])
        return Assessment(cause, owner, DEV if owner == SITE and item.rule in ("R1", "E5") else "", conf, "one meter: the primer's usual cause", check)
    if item.kind == "catch_up":
        central = any("central data collection" in e for e in item.evidence)
        return Assessment("No meter fault: readings were missed and tonight's reading covers those nights, so the bill is correct"
                          + ("; all missed the same nights in different buildings, so one gap in central data collection" if central else ""),
                          DEV, "", "high", "the missed nights are visible in the readings", "Find out why these meters were not read on the missed nights, and whether other meters were affected.")
    if item.kind == "identical_drop":
        return Assessment(f"One software or data step subtracted the same amount from {len(ms)} meters on {night.night:%d %b}", DEV, "",
                          "medium", "an identical amount on unrelated meters points to one cause; the exact step is unknown",
                          f"Find what changed on {night.night:%d %b} (corrections, decoding, unit handling); check other meters for the same shift; hold these bills.")
    if item.kind == "never_commissioned":
        return Assessment("New meters not commissioned: no energy counted (or not reaching us) since installation", SITE, DEV,
                          "high that they never counted; medium on where it breaks",
                          "every meter failed the night after installation with water flowing and a normal temperature rise",
                          "Read each meter's display. If it shows 0 kWh, commission the energy calculation. If it shows kWh increasing, "
                          "the developer must fix how we read it. Review the installation procedure: these were all new installations.")
    if item.kind == "building_wide" and item.rule == "T3":
        b = night.buildings.get(item.building, {})
        return Assessment(f"Central plant supplying water too warm to {b.get('building_name', item.building)} since {since:%d %b}", PLANT, "",
                          "high that it is plant-side; cannot tell whole plant or one branch",
                          f"all floors affected at once; but only {len(ms)} of {b.get('meters_checked', '?')} meters are flagged",
                          "Check the chiller and supply temperature to this building, and whether one branch or riser serves the flagged flats.")
    if item.kind == "gateway" and item.rule == "U2":
        gw = ms[0].gateway
        return Assessment(f"Gateway {gw} (or the software handling it) resending stored readings since {since:%d %b}", DEV, SITE, "high",
                          f"{len(ms)} meters behind one gateway, frozen from the same night",
                          f"Check {gw}'s connection and logs and whether it polls its meters; if needed the site team power-cycles or replaces it. "
                          "Make sure these flats are not billed 0 for the frozen nights.")
    if item.kind == "install_batch":
        weeks_after = min((since - x.installed).days for x in ms)
        if weeks_after > 30:
            return Assessment(f"One event around {since:%d %b} on meters installed together that had worked for {weeks_after // 7} weeks: "
                              "a settings or firmware change (e.g. heating mode) or a site visit; we cannot tell which from this data",
                              SITE, DEV, "high that it is one shared cause; low on which",
                              f"same install week, same fault, started within {(max(x.fault_since for x in money.meters if x.fault_since) - since).days + 1} nights",
                              "Check the mode and sensor positions on 2-3 of these meters; the developer checks whether settings or firmware "
                              f"were changed on these meters around {since:%d %b}.")
        base = primer(item.rule, ms[0])
        return Assessment(f"Installation problem on meters installed together: {base[0]}", SITE, "", "medium",
                          "same install week, fault soon after", base[3])
    # any other group: the primer's cause, shared by the group
    cause, owner, conf, check = primer(item.rule, ms[0])
    return Assessment(f"One shared cause ({item.kind.replace('_', ' ')}): {cause}", owner, "", "medium",
                      "the group shares a gateway, batch or building", check)


def _urgency(item: Item, money: ItemMoney) -> tuple[str, str]:
    per, total = abs(money.aed_per_night), abs(money.aed_total)
    credit_risk = any("credit to the resident" in n for x in money.meters for n in x.notes)
    if credit_risk:
        return "high", "a negative reading would credit the resident if billed; hold the bill before the billing run"
    if item.kind == "building_wide" and item.rule == "T3":
        return "high", "residents are getting poor cooling; " + money.revenue_note
    if money.direction == "too high" and total >= 100:
        return "high", f"resident over-billed by AED {total:.2f} so far: dispute and refund risk"
    if per >= 50:
        return "high", f"AED {per:.2f} a night at risk"
    if per >= 10 or (money.direction != "unaffected" and any("unless checked" in x.status for x in money.meters)):
        return "medium", f"AED {per:.2f} a night at risk" + ("; this error reaches the bill unless checked" if per < 10 else "")
    return "low", "no bill effect" if money.direction == "unaffected" else f"AED {per:.2f} a night"


def assess(item: Item, night: Night, money: ItemMoney, patterns: list | None = None) -> Assessment:
    a = _group_cause(item, night, money)
    a.urgency, reason = _urgency(item, money)
    a.urgency_reason = reason[:1].upper() + reason[1:]   # shown as a sentence
    for mid in item.meters:
        m = night.meters[mid]
        for rule in sorted(real_problems(m) - {item.rule}):   # every separate problem the item's cause does not cover
            cause, owner, _, check = primer(rule, m)
            a.extra_lines.append({"unit": m.unit, "meter_id": mid, "rule": rule, "cause": cause, "owner": owner, "check": check})
    for p in patterns or []:
        if item.item_id in p["items"] and p["kind"] == "same fixed value" and len(p.get("buildings", [])) > 1:
            # the same exact value in several buildings points to a settings or software change, not a local fault
            if DEV not in (a.owner, a.also_owner):
                a.also_owner = DEV if not a.also_owner else f"{a.also_owner}, {DEV}"
            linked = [i for i in p["items"] if i != item.item_id]
            a.check += (f" Developer: the same exact value appears on meters in other buildings ({', '.join(linked)}); "
                        "check whether a settings or firmware change was applied to these meters around the start dates.")
            a.confidence_note += "; same fixed value in other buildings suggests a settings or software change"
    return a
