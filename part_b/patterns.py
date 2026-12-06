"""Patterns worth a look: links across items that are not strong enough to merge groups, but a good analyst would
mention. They are added to each item's evidence (so work orders can cite them) and listed in the summary.

  same fixed value   the same temperature rise to 0.1 C on every faulty night, on meters in different items.
                     Real readings vary night to night, so this looks like a fixed or substituted value.
  floor cluster      one rule on 3+ meters on two neighbouring floors of a building, spread over several items.
                     Possibly separate faults, but one site visit can cover them.
"""
from collections import defaultdict

from .data import Night
from .faults import fault_start

MIN_FIXED_NIGHTS = 3
MIN_CLUSTER = 3


def find(night: Night, items: list) -> list[dict]:
    item_of = {mid: it.item_id for it in items for mid in it.meters}
    name = lambda b: night.buildings.get(b, {}).get("building_name", b)  # noqa: E731
    out = []

    fixed, short = defaultdict(list), defaultdict(list)
    for m in night.meters.values():
        if m.main_rule == "U2":
            continue  # frozen readings repeat every value by definition; that is already their fault
        start, _ = fault_start(m)
        rises = [round(u.rise, 1) for u in m.uses if u.night >= start]
        if len(set(rises)) == 1 and rises and rises[0] != 0.0:
            (fixed if len(rises) >= MIN_FIXED_NIGHTS else short)[rises[0]].append((m, len(rises)))
    for value, found in sorted(fixed.items()):
        # a value is established by meters showing it 3+ nights; meters showing it on every (fewer) faulty night so far join
        also = [(m, n) for m, n in short.get(value, []) if n >= 2]
        ms = [m for m, _ in found + also]
        ids = sorted({item_of[m.meter_id] for m in ms})
        if len(ids) >= 2:
            extra = f"; also {', '.join(f'{m.unit} ({n} nights so far)' for m, n in also)}" if also else ""
            out.append({"kind": "same fixed value", "items": ids, "meters": sorted(m.meter_id for m in ms),
                        "buildings": sorted({m.building for m in ms}),
                        "text": f"Temperature rise exactly {value:+.1f} C on every faulty night on {len(found)} meters "
                                f"({', '.join(sorted(m.unit for m, _ in found))}){extra}, in "
                                f"{', '.join(sorted({name(m.building) for m in ms}))}: real readings vary from night to night, "
                                "so this looks like a fixed or substituted value (a meter setting or the software), not a measurement"})

    by = defaultdict(list)
    for m in night.meters.values():
        by[(m.building, m.main_rule)].append(m)
    for (b, rule), ms in sorted(by.items()):
        seen: list[set] = []
        for f in sorted({m.floor for m in ms}):
            c = [m for m in ms if f <= m.floor <= f + 1]
            ids = {item_of[m.meter_id] for m in c}
            mids = {m.meter_id for m in c}
            if len(c) < MIN_CLUSTER or len(ids) < 2 or any(mids <= s for s in seen):
                continue
            seen.append(mids)
            starts = [fault_start(m)[0] for m in c]
            out.append({"kind": "floor cluster", "items": sorted(ids), "meters": sorted(mids),
                        "text": f"{len(c)} of the {len(ms)} {rule} meters in {name(b)} are on floors {f}-{f + 1} "
                                f"({', '.join(sorted(m.unit for m in c))}; gateways {', '.join(sorted({m.gateway for m in c}))}), "
                                f"faults starting {min(starts):%d %b} to {max(starts):%d %b}: possibly separate faults, "
                                "but one site visit can cover them"})
    by_item = defaultdict(list)
    for p in out:
        for i in p["items"]:
            by_item[i].append(p["text"])
    linked = defaultdict(set)
    for p in out:
        for i in p["items"]:
            linked[i] |= set(p["items"]) - {i}
    for it in items:
        it.evidence = list(it.evidence) + [f"Pattern: {t}" for t in by_item.get(it.item_id, [])]
        it.nearby = sorted(set(it.nearby) | linked.get(it.item_id, set()))   # linked items count as nearby for the AI
    return out
