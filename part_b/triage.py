"""Morning triage: one night's flags in, a ranked summary and draft work orders out. Nothing is sent.

    python -m part_b.triage                         # sample night (sample_data/partB)
    python -m part_b.triage --data path/to/night    # another night's files, same columns

Writes runs/partB/<night>/triage.json (read by the review page) and morning_summary.md.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from collections import defaultdict

from common import config, runlog

from . import causes, data, grouping, money, patterns, writer
from .faults import fault_start, real_problems

RULE_WORDS = {
    "R1": "running total went down", "R2": "running total reset to zero", "R3": "running total is negative",
    "E1": "0 kWh although water flowed", "E2": "energy stopped counting while water flowed",
    "E3": "very low energy for the water used", "E4": "very high energy for the water used",
    "E5": "meter's power does not match flow x temperature difference", "T1": "temperature out of range",
    "T2": "return colder than supply", "T3": "supply too warm", "F1": "water flowing backwards",
    "F2": "water flowing with no temperature difference", "U1": "tonight 4x the usual use",
    "U2": "all values identical to previous readings", "mixed": "several rules",
}
ASSUMPTIONS = [
    "Tariff AED {tariff} per kWh and the constants below come from the night's tariff_EXAMPLE.json. "
    "AED per night = (estimated real use - recorded use) x tariff.",
    "Real use is estimated with the first usable method for the meter's rule: physics ({k} x water x temperature rise), "
    "water x {kwh_m3} kWh/m3, own history (average of up to 7 good nights before the fault), or typical nightly use.",
    "Within 20% of the estimate counts as unaffected (healthy meters vary 5-11% night to night).",
    "Nights are counted from when the readings show the fault; faults older than our 14 nights of readings use the flag "
    "file's nights-in-a-row and say 'at least'.",
    "Negative readings (running total went down) are not counted as money; they are shown as a credit risk if billed as-is.",
    "Frozen readings (U2) are delayed money: the meter keeps counting and the next fresh reading catches up.",
    "F2 (water flowing, no temperature rise) and catch-up readings have no bill effect, by CHS's own rule severities.",
    "Money counts only where the energy figure is actually wrong. A High-severity flag whose energy still matches the "
    "meter's own history (e.g. an unplugged temperature sensor while kWh keeps counting normally) shows AED 0; its bill "
    "is listed as probably safe to release after a quick check, since CHS holds or estimates High-severity bills.",
    "A meter with several separate problems takes its money from the costliest one (not the most severe); the others are "
    "listed in its work order.",
]


def out_dir(night) -> Path:
    return config.RUNS / "partB" / night.isoformat()


def _building_name(night: data.Night, b: str) -> str:
    return night.buildings.get(b, {}).get("building_name", b) if b != "several" else "several buildings"


def _since_words(m, rule, night) -> str:
    start, _ = fault_start(m, rule)
    return "tonight" if start == night.night else f"since {start:%d %b}"


def _summary_line(item: grouping.Item, night: data.Night, mo: money.ItemMoney) -> str:
    ms = [night.meters[x] for x in item.meters]
    if len(ms) == 1:
        m, mm = ms[0], mo.meters[0]
        since = mm.fault_since or m.first_flagged
        when = f"since at least {since:%d %b}" if mm.nights_text.startswith("at least") else f"since {since:%d %b}"
        if item.kind == "second_problem":
            return f"{m.unit}, floor {m.floor}, {m.gateway}: {RULE_WORDS.get(item.rule, item.rule)} (second problem, see {item.parent})"
        others = sorted(real_problems(m) - {item.rule})   # only problems the title's rule does not already explain
        plus = "; ".join(f"{RULE_WORDS.get(r, r)}, {_since_words(m, r, night)}" for r in others)
        return f"{m.unit}, floor {m.floor}, {m.gateway}: {RULE_WORDS.get(item.rule, item.rule)} {when}" + (f" (+ {plus})" if plus else "")
    return f"{grouping.LABEL[item.kind]}, {len(ms)} meters ({_building_name(night, item.building)}): {RULE_WORDS.get(item.rule, item.rule)}"


def _split_other_owners(it, mo, a, night, by_id, money_of) -> list:
    """Problems on this item's meters that another team fixes get their own item and work order ("one per job, each
    addressed to the right owner"); their money stays counted in the parent item, so nothing is counted twice."""
    other = defaultdict(list)
    for p in a.extra_lines:
        if p["owner"] != a.owner:
            other[p["owner"]].append(p)
    a.extra_lines = [p for p in a.extra_lines if p["owner"] == a.owner]
    out = []
    for owner, ps in other.items():
        rules = sorted({p["rule"] for p in ps})
        sec = grouping.Item(f"{it.item_id}+{owner.replace(' ', '_')}", "second_problem", it.building,
                            rules[0] if len(rules) == 1 else "mixed", sorted({p["meter_id"] for p in ps}),
                            evidence=[f"Found with {it.item_id}; this part is for the {owner}"], nearby=[it.item_id])
        sec.parent = it.item_id
        metas = []
        for mid in sec.meters:
            m = night.meters[mid]
            rule = next(p["rule"] for p in ps if p["meter_id"] == mid)
            metas.append(money.MeterMoney(mid, m.unit, rule, "none", "-", None, None, 0.0, 0, "-", 0.0, "unaffected",
                                          "money counted under " + it.item_id, fault_start(m, rule)[0],
                                          [f"money for this meter is counted under {it.item_id}"]))
        sec_mo = money.ItemMoney(0.0, 0.0, "unaffected", metas)
        sec_a = causes.Assessment("; ".join(dict.fromkeys(p["cause"] for p in ps)), owner, "", "as for " + it.item_id,
                                  "a separate problem on the same meters", " ".join(dict.fromkeys(p["check"] for p in ps)),
                                  a.urgency, f"Linked to {it.item_id}: {a.urgency_reason}")
        by_id[sec.item_id] = sec
        money_of[sec.item_id] = sec_mo
        it.nearby = sorted(set(it.nearby) | {sec.item_id})
        out.append((sec, sec_mo, sec_a))
    return out


def _credit(item, mo, money_of) -> float:
    """Credit if billed as-is for this item's meters. A second problem carries its meters' credit from the parent item
    (it is the developer's job to fix the total), but the hold list counts it only once, under the parent."""
    if item.kind == "second_problem":
        parent = money_of[item.parent]
        return round(sum(x.credit_if_billed_aed for x in parent.meters if x.meter_id in item.meters), 2)
    return round(sum(x.credit_if_billed_aed for x in mo.meters), 2)


def build_facts(item, night, mo, a, by_id, money_of) -> dict:
    ms = {x.meter_id: x for x in mo.meters}
    notes = sorted({f"{x.unit}: {n}" for x in mo.meters for n in x.notes if "first flagged" in n or "first reading in our data" in n})
    return {
        "item_id": item.item_id,
        "item_type": grouping.LABEL[item.kind],
        "building": _building_name(night, item.building),
        "rule": f"{item.rule} ({RULE_WORDS.get(item.rule, item.rule)})",
        "table_cause": a.cause, "confidence": a.confidence, "confidence_note": a.confidence_note,
        "owner": a.owner, "also_owner": a.also_owner, "check": a.check,
        "urgency": a.urgency, "urgency_reason": a.urgency_reason,
        "credit_if_billed_aed": _credit(item, mo, money_of),
        "money": {"aed_per_night": mo.aed_per_night, "aed_so_far": mo.aed_total, "direction": mo.direction,
                  "status": sorted({x.status for x in mo.meters}), "methods": sorted({x.method for x in mo.meters}),
                  "revenue_note": mo.revenue_note},
        "meters": [{"meter_id": mid, "unit": night.meters[mid].unit, "floor": night.meters[mid].floor,
                    "gateway": night.meters[mid].gateway, "rules": sorted(night.meters[mid].rules),
                    "installed": night.meters[mid].installed.isoformat(),
                    "fault_since": ms[mid].fault_since.isoformat() if ms[mid].fault_since else None,
                    "nights": ms[mid].nights_text, "aed_per_night": ms[mid].aed_per_night,
                    "recorded_kwh_per_night": ms[mid].recorded_kwh, "estimated_kwh_per_night": ms[mid].estimate_kwh,
                    "method": ms[mid].method, "notes": ms[mid].notes} for mid in item.meters],
        "extra_problems": a.extra_lines,
        "evidence": item.evidence,
        "also_seen_as": item.also_seen,
        "removed_from_group": [{"meter_id": m, "reason": r} for m, r in item.removed],
        "nearby_items": [{"item_id": o, "summary": _summary_line(by_id[o], night, money_of[o])} for o in item.nearby],
        "data_notes": notes,
    }


def run(folder: Path) -> dict:
    t0 = time.perf_counter()
    night = data.load(folder)
    runlog.start(f"partB_{night.night.isoformat()}")
    items = grouping.group(night)
    found = patterns.find(night, items)
    by_id = {it.item_id: it for it in items}
    money_of = {it.item_id: money.for_item(it, night) for it in items}
    for it in items:   # a single meter's title and cause follow its costliest problem, not just its most severe flag
        mm = money_of[it.item_id].meters[0]
        if it.kind == "single" and mm.rule != it.rule and mm.direction != "unaffected":
            it.rule = mm.rule
    assessed = [(it, money_of[it.item_id], causes.assess(it, night, money_of[it.item_id], found)) for it in items]
    for it, mo, a in list(assessed):
        assessed += _split_other_owners(it, mo, a, night, by_id, money_of)
    rows = [(it, mo, a, build_facts(it, night, mo, a, by_id, money_of)) for it, mo, a in assessed]
    written = writer.write_all([r[3] for r in rows])

    def rank_key(r):
        it, mo, a, _ = r
        if it.kind == "second_problem":   # right after the item it was found with
            parent = money_of[it.parent]
            return (parent.direction == "unaffected", -abs(parent.aed_total), -abs(parent.aed_per_night), it.parent, 1)
        return (mo.direction == "unaffected", -abs(mo.aed_total), -abs(mo.aed_per_night), it.item_id, 0)

    order = sorted(range(len(rows)), key=lambda i: rank_key(rows[i]))
    out_items = []
    for rank, i in enumerate(order, start=1):
        it, mo, a, facts = rows[i]
        w = written[i]
        out_items.append({
            "rank": rank, "item_id": it.item_id, "kind": it.kind, "label": grouping.LABEL[it.kind],
            "building": facts["building"], "rule": facts["rule"], "summary": _summary_line(it, night, mo),
            "meter_count": len(it.meters), "money": facts["money"], "meters": facts["meters"],
            "cause": a.cause, "confidence": a.confidence, "confidence_note": a.confidence_note,
            "owner": a.owner, "also_owner": a.also_owner, "urgency": a.urgency, "urgency_reason": a.urgency_reason,
            "extra_problems": a.extra_lines, "evidence": it.evidence, "also_seen_as": it.also_seen,
            "removed_from_group": facts["removed_from_group"], "nearby_items": facts["nearby_items"],
            "data_notes": facts["data_notes"],
            "ai": w["ai"], "work_order": w["work_order"], "work_order_source": w["source"], "rejected": w["rejected"],
        })
    kinds: dict = {}
    for it, mo, _, _ in rows:
        for k, (pn, tot) in mo.by_kind().items():
            v = kinds.setdefault(k, [0.0, 0.0])
            v[0] += pn
            v[1] += tot
    k = lambda key: [round(abs(x), 2) for x in kinds.get(key, [0.0, 0.0])]  # noqa: E731
    tariff = night.tariff_per_kwh
    result = {
        "night": night.night.isoformat(), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm_mode": config.LLM_MODE, "seconds": round(time.perf_counter() - t0, 1),
        "counts": {"flags": night.flag_count, "meters": len(night.meters), "items": len(out_items),
                   "groups": sum(1 for x in out_items if x["kind"] != "single"),
                   "singles": sum(1 for x in out_items if x["kind"] == "single"),
                   "ai_written": sum(1 for x in out_items if x["work_order_source"] == "ai")},
        "totals": {
            # [per night, so far]. Not one "loss" number: billed errors reach the bill, held bills are cash delayed,
            # frozen readings catch up by themselves.
            "lost_unless_checked": k("too low|billed"), "held_or_estimated": k("too low|held"), "delayed_frozen": k("too low|delayed"),
            "overbilled": [round(a + b, 2) for a, b in zip(k("too high|billed"), k("too high|held"))],
            "overbilled_reaching_bill": k("too high|billed"),
            "no_bill_effect_items": sum(1 for x in out_items if x["money"]["direction"] == "unaffected")},
        "urgent_no_bill_effect": [x["item_id"] for x in out_items if x["money"]["direction"] == "unaffected" and x["urgency"] == "high"],
        "hold_before_billing": sorted(
            [{"item_id": it.item_id, "summary": _summary_line(it, night, mo), "units": [x.unit for x in mo.meters if x.credit_if_billed_aed],
              "credit_if_billed_aed": round(sum(x.credit_if_billed_aed for x in mo.meters), 2)}
             for it, mo, _, _ in rows if any(x.credit_if_billed_aed for x in mo.meters)],
            key=lambda h: h["credit_if_billed_aed"]),
        "release_after_check": [
            {"item_id": it.item_id, "unit": x.unit, "rule": x.rule, "aed_per_night": round(x.estimate_kwh * tariff, 2),
             "why": f"{x.rule} is High severity but recorded {x.recorded_kwh} kWh a night against {x.estimate_kwh} expected ({x.method})"}
            for it, mo, _, _ in rows for x in mo.meters
            if x.severity == "High" and x.direction == "unaffected" and x.method != "none" and x.estimate_kwh],
        "patterns": found,
        "assumptions": [a.format(tariff=tariff, kwh_m3=night.tariff["typical_kwh_per_m3"], k=night.tariff["conversion_constant"])
                        for a in ASSUMPTIONS],
        "data_notes": night.data_notes,
        "items": out_items,
    }
    d = out_dir(night.night)
    d.mkdir(parents=True, exist_ok=True)
    (d / "triage.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    (d / "morning_summary.md").write_text(render_markdown(result))
    runlog.event("partB_done", night=result["night"], counts=result["counts"], totals=result["totals"], seconds=result["seconds"])
    return result


def render_markdown(r: dict) -> str:
    t, c = r["totals"], r["counts"]
    by = {x["item_id"]: x for x in r["items"]}
    lines = [f"# Morning triage, night of {r['night']}", "",
             f"{c['flags']} flags on {c['meters']} meters grouped into **{c['items']} items** ({c['groups']} groups, {c['singles']} single meters). "
             "Drafts only: nothing has been sent.", "",
             f"- **Revenue lost unless checked** (billed as recorded): AED {t['lost_unless_checked'][0]:,.2f} a night, AED {t['lost_unless_checked'][1]:,.2f} so far",
             f"- **Held or estimated bills** (cash delayed; lost only if the estimate is wrong): AED {t['held_or_estimated'][0]:,.2f} a night, AED {t['held_or_estimated'][1]:,.2f} so far",
             f"- **Delayed, frozen readings** (catch up on the next fresh reading): AED {t['delayed_frozen'][0]:,.2f} a night, AED {t['delayed_frozen'][1]:,.2f} so far",
             f"- **Residents over-billed** (refund risk): AED {t['overbilled'][0]:,.2f} a night, AED {t['overbilled'][1]:,.2f} so far",
             f"- **No bill effect:** {t['no_bill_effect_items']} items (listed last)", ""]
    if r["data_notes"]:
        lines += ["## Problems in tonight's files", *[f"- {n}" for n in r["data_notes"]], ""]
    if r["hold_before_billing"]:
        lines += ["## Hold before the billing run (a running total went down: billed as-is, the resident gets a credit)",
                  *[f"- **{h['summary']}**: credit of AED {abs(h['credit_if_billed_aed']):,.2f} if billed as-is ({', '.join(h['units'])})"
                    for h in r["hold_before_billing"]], ""]
    if r["release_after_check"]:
        tot = sum(x["aed_per_night"] for x in r["release_after_check"])
        lines += [f"## Held bills probably safe to release after a quick check ({len(r['release_after_check'])} meters, about AED {tot:,.2f} a night)",
                  "High-severity flags (so CHS holds or estimates the bill) whose energy still matches the meter's own history:",
                  *[f"- {x['unit']} ({x['rule']}): {x['why']}" for x in r["release_after_check"]], ""]
    if r["urgent_no_bill_effect"]:
        lines += ["## Urgent, but no effect on the bill", *[f"- **{by[i]['summary']}**: {by[i]['cause']} ({by[i]['owner']}). {by[i]['urgency_reason']}"
                                                         for i in r["urgent_no_bill_effect"]], ""]
    if r["patterns"]:
        lines += ["## Patterns worth a look", *[f"- {p['text']} (items: {', '.join(p['items'])})" for p in r["patterns"]], ""]
    lines += [
             "| # | Item | Meters | AED/night | AED so far | Bill | Cause | Confidence | Owner | Urgency |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["items"]:
        m = x["money"]
        lines.append(f"| {x['rank']} | {x['summary']} | {x['meter_count']} | {m['aed_per_night']:,.2f} | {m['aed_so_far']:,.2f} | "
                     f"{m['direction']} | {x['cause']} | {x['confidence']} | {x['owner']} | {x['urgency']} |")
    lines += ["", "## Assumptions", *[f"- {a}" for a in r["assumptions"]], "", "## Items"]
    for x in r["items"]:
        m, wo = x["money"], x["work_order"]
        lines += ["", f"### {x['rank']}. {x['summary']}",
                  f"- **Money:** AED {m['aed_per_night']:,.2f} a night, AED {m['aed_so_far']:,.2f} so far, bill {m['direction']} "
                  f"({'; '.join(m['status'])}). Method: {'; '.join(m['methods'])}." + (f" {m['revenue_note']}." if m['revenue_note'] else ""),
                  f"- **Cause:** {x['cause']} (confidence: {x['confidence']}; {x['confidence_note']})",
                  f"- **Owner / urgency:** {x['owner']}{' (then ' + x['also_owner'] + ')' if x['also_owner'] else ''}, {x['urgency']}: {x['urgency_reason']}",
                  *[f"- **Evidence:** {e}" for e in x["evidence"]],
                  *([f"- **Also seen as:** {', '.join(x['also_seen_as'])}"] if x["also_seen_as"] else []),
                  *[f"- **Second problem:** {p['unit']} {p['rule']}: {p['cause']} ({p['owner']})" for p in x["extra_problems"]],
                  *[f"- **Data note:** {n}" for n in x["data_notes"]]]
        if x["ai"]:
            j = x["ai"]["cause_judgement"]
            lines.append(f"- **AI suggestion (unverified):** {j['cause']}: {j['why']}")
            if x["ai"].get("possible_link"):
                lines.append(f"- **AI possible link:** {x['ai']['possible_link']['item_id']}: {x['ai']['possible_link']['why']}")
        lines += [f"- **Draft work order ({x['work_order_source']}) to {wo['to']}:** {wo['title']}",
                  f"  - What to check: {wo['what_to_check']}", f"  - Where: {wo['where']}",
                  f"  - Why it matters: {wo['why_it_matters']}", f"  - Urgency: {wo['urgency']}"]
        if x["rejected"]:
            lines.append(f"  - AI text not used: {'; '.join(x['rejected'])}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_B))
    args = ap.parse_args(argv)
    try:
        r = run(Path(args.data))
    except data.DataError as e:
        sys.exit(f"Cannot read the night's files: {e}")
    t, c = r["totals"], r["counts"]
    print(f"Night {r['night']}: {c['flags']} flags, {c['meters']} meters -> {c['items']} items ({c['groups']} groups, {c['singles']} singles); "
          f"{c['ai_written']} work orders written by AI, the rest from templates. {r['seconds']} s, LLM mode {r['llm_mode']}.")
    print(f"Lost unless checked AED {t['lost_unless_checked'][0]:,.2f}/night | held/estimated {t['held_or_estimated'][0]:,.2f} | "
          f"delayed (frozen) {t['delayed_frozen'][0]:,.2f} | over-billed {t['overbilled'][0]:,.2f} | no bill effect: {t['no_bill_effect_items']} items")
    print(f"Urgent with no bill effect: {r['urgent_no_bill_effect']} | patterns: {len(r['patterns'])}\n")
    for x in r["items"][:12]:
        print(f"{x['rank']:3}. {x['summary'][:70]:70} AED {x['money']['aed_per_night']:8.2f}/n {x['money']['aed_so_far']:9.2f} "
              f"{x['money']['direction']:10} {x['owner']:14} {x['urgency']:6} [{x['work_order_source']}]")
    print(f"\nSaved {out_dir(datetime.fromisoformat(r['night']).date())}/triage.json and morning_summary.md")


if __name__ == "__main__":
    main(sys.argv[1:])
