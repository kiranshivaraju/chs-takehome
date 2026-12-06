"""Compare grouping approach A (sequential) vs B (independent checks, then resolve by priority) on the real data."""
import collections
import csv
from datetime import date
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "sample_data" / "partB"
d = date.fromisoformat
F = list(csv.DictReader(open(D / "reading_flag.csv")))
M = {r["meter_id"]: r for r in csv.DictReader(open(D / "meters.csv"))}
BL = {r["building_id"]: r for r in csv.DictReader(open(D / "buildings.csv"))}
R = collections.defaultdict(list)
for r in csv.DictReader(open(D / "readings_last14.csv")):
    R[r["meter_id"]].append(r)
SEV = {"High": 0, "Medium": 1, "Low": 2}
START, INSTALL, MIN_BATCH = 2, 7, 3

# step 1: one item per meter
info = {}
for f in F:
    info.setdefault(f["meter_id"], []).append(f)
info = {m: dict(b=fs[0]["building_id"], rules={f["rule"] for f in fs},
                main=sorted(fs, key=lambda f: SEV[f["severity"]])[0]["rule"],
                start=min(d(f["first_flagged_night"]) for f in fs), gw=M[m]["gateway_id"],
                floor=int(M[m]["floor"]), inst=d(M[m]["installed"])) for m, fs in info.items()}
span = lambda xs: (max(xs) - min(xs)).days


# ---------- each check, run on a set of meters; returns candidate groups (name, [meters]) ----------
def catch_up(ms):
    out = []
    for m in ms:
        if info[m]["main"] == "U1":
            n = sorted(d(r["night"]) for r in R[m])
            if (n[-1] - n[-2]).days > 1:
                out.append(m)
    return [("catch-up after missed nights", out)] if out else []


def identical_drop(ms):
    drops = collections.defaultdict(list)
    for m in ms:
        if "R1" in info[m]["rules"] and "R2" not in info[m]["rules"]:
            rows = sorted(R[m], key=lambda r: r["night"])
            drops[round(float(rows[-2]["cooling_kwh"]) - float(rows[-1]["cooling_kwh"]), 1)].append(m)
    return [(f"identical drop {k}", v) for k, v in drops.items() if len(v) > 1]


def never_commissioned(ms):
    """Started failing within 2 nights of installation, 0 kWh on every night since, but cooling was used
    (water flowed and came back at least 1 C warmer), so the meter is not counting: never set up properly.
    Water flowing with no temperature rise is NOT caught here: that can be an empty flat (meter right)."""
    by = collections.defaultdict(list)
    for m in ms:
        if (info[m]["start"] - info[m]["inst"]).days > 2:
            continue
        rows = [r for r in sorted(R[m], key=lambda r: r["night"]) if d(r["night"]) >= info[m]["inst"]]
        pairs = list(zip(rows, rows[1:]))
        if not pairs:
            continue
        zero = all(float(b["cooling_kwh"]) - float(a["cooling_kwh"]) == 0 for a, b in pairs)
        used = all(float(b["volume_m3"]) > float(a["volume_m3"]) and float(b["return_c"]) - float(b["supply_c"]) >= 1.0 for a, b in pairs)
        if zero and used:
            by[info[m]["b"]].append(m)
    return [(f"never commissioned {b}", v) for b, v in by.items()]


def building_wide(ms):
    by = collections.defaultdict(list)
    for m in ms:
        by[(info[m]["b"], info[m]["main"])].append(m)
    return [(f"building-wide {b} {r}", v) for (b, r), v in by.items()
            if len(v) / int(BL[b]["meters_checked"]) > 0.10 and len({info[m]["floor"] for m in v}) >= int(BL[b]["floors"]) / 2]


def gateway(ms):
    by = collections.defaultdict(list)
    for m in ms:
        by[(info[m]["b"], info[m]["gw"], info[m]["main"])].append(m)
    return [(f"gateway {b} {g} {r}", v) for (b, g, r), v in by.items() if len(v) > 1 and span([info[x]["start"] for x in v]) <= START]


def install_batch(ms):
    by = collections.defaultdict(list)
    for m in ms:
        by[(info[m]["b"], info[m]["main"])].append(m)
    out = []
    for (b, r), v in by.items():
        v = sorted(v, key=lambda m: info[m]["inst"])
        cluster = []
        for m in v:  # grow clusters of meters installed within INSTALL days and started within START nights
            if cluster and (span([info[x]["inst"] for x in cluster + [m]]) > INSTALL or span([info[x]["start"] for x in cluster + [m]]) > START):
                if len(cluster) >= MIN_BATCH:
                    out.append((f"install batch {b} {r}", cluster))
                cluster = []
            cluster.append(m)
        if len(cluster) >= MIN_BATCH:
            out.append((f"install batch {b} {r}", cluster))
    return out


def label(groups, all_meters):
    owner = {}
    for name, ms in groups:
        for m in ms:
            owner[m] = name
    for m in all_meters:
        owner.setdefault(m, "single")
    return owner


ALL = list(info)

# ---------- A: sequential, each step only sees unclaimed meters ----------
def sequential(order):
    left, groups = set(ALL), []
    for check in order:
        for name, ms in check(sorted(left)):
            groups.append((name, ms))
            left -= set(ms)
    return groups

A = sequential([catch_up, identical_drop, never_commissioned, building_wide, gateway, install_batch])

# ---------- B: every check on all meters, then resolve by priority ----------
PRIORITY = [catch_up, identical_drop, never_commissioned, building_wide, install_batch, gateway]
candidates = [(p, name, ms) for p, check in enumerate(PRIORITY) for name, ms in check(ALL)]
won, B_groups, also = {}, collections.defaultdict(list), collections.defaultdict(set)
for p, name, ms in sorted(candidates, key=lambda c: c[0]):
    for m in ms:
        if m in won:
            also[won[m]].add(name)
        else:
            won[m] = name
            B_groups[name].append(m)
B = [(n, ms) for n, ms in B_groups.items()]

la, lb = label(A, ALL), label(B, ALL)
rows = collections.OrderedDict()
for name, ms in A + B:
    key = tuple(sorted(ms))
for m in ALL:
    rows.setdefault((la[m], lb[m]), []).append(m)
print(f"{'A (sequential) put these meters in':45} {'B (independent + priority) put them in':45} meters")
for (a, b), ms in sorted(rows.items(), key=lambda kv: (kv[0][0] == 'single', kv[0])):
    if a == "single" and b == "single":
        continue
    print(f"{a:45} {b:45} {len(ms):>3}  {' '.join(info[m]['b'][-1] + '-' + m[5:] for m in ms[:6])}{' ...' if len(ms) > 6 else ''}")
print(f"{'single':45} {'single':45} {len(rows.get(('single', 'single'), [])):>3}")
print(f"\nA: {len(A)} groups + {sum(1 for m in ALL if la[m] == 'single')} singles   |   "
      f"B: {len(B)} groups + {sum(1 for m in ALL if lb[m] == 'single')} singles")
print("B's 'also seen as' evidence:")
for g, names in also.items():
    print(f"   {g}: also matched {sorted(names)}")
