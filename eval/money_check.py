"""Prototype of the money table, run on every flagged meter, used to review the table against the data.

    python3 eval/money_check.py
"""
import collections
import csv
import io
import contextlib
import runpy
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "sample_data" / "partB"
d = date.fromisoformat
TARIFF, KWH_PER_M3, BAND = 0.50, 2.326, 0.20
TONIGHT = d("2026-11-26")
F = list(csv.DictReader(open(D / "reading_flag.csv")))
M = {r["meter_id"]: r for r in csv.DictReader(open(D / "meters.csv"))}
R = collections.defaultdict(list)
for r in csv.DictReader(open(D / "readings_last14.csv")):
    R[r["meter_id"]].append(r)
WINDOW_START = min(d(r["night"]) for rs in R.values() for r in rs)
SEV = {"High": 0, "Medium": 1, "Low": 2}
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(str(ROOT / "eval" / "grouping_compare.py"))
group_of = G["won"]

flags = collections.defaultdict(list)
for f in F:
    flags[f["meter_id"]].append(f)

ORDER = {  # rule -> method order
    "R1": "HT", "R2": "HT", "R3": "HT", "E1": "PHWT", "E2": "PHWT", "E3": "WHT", "E4": "WHT", "E5": "HT",
    "T1": "HWT", "T2": "HWT", "T3": "HT", "F1": "HT", "F2": "", "U1": "HT", "U2": "HT",
}
STATUS = {"High": "held/estimated", "Medium": "billed unless checked", "Low": "no bill effect"}


def nights(m):
    """Per-night rows: (night, kWh, m3, supply, return, flow, days since previous reading)."""
    rd = sorted(R[m], key=lambda r: r["night"])
    out = []
    for a, b in zip(rd, rd[1:]):
        gap = (d(b["night"]) - d(a["night"])).days
        out.append(dict(night=d(b["night"]), kwh=float(b["cooling_kwh"]) - float(a["cooling_kwh"]),
                        m3=float(b["volume_m3"]) - float(a["volume_m3"]), s=float(b["supply_c"]), r=float(b["return_c"]),
                        flow=float(b["flow_m3h"]), gap=gap, same=all(a[k] == b[k] for k in ("cooling_kwh", "volume_m3", "flow_m3h", "power_kw", "supply_c", "return_c"))))
    return out


def fault_start(m, rule, ns, flagged):
    """When the readings show the problem starting (rules with a clear signature); else the flag's own date."""
    sig = {"E1": lambda n: n["kwh"] == 0 and n["m3"] > 0, "E2": lambda n: n["kwh"] == 0 and n["m3"] > 0,
           "U2": lambda n: n["same"], "T2": lambda n: n["r"] < n["s"],
           "R1": lambda n: n["kwh"] < 0, "R2": lambda n: n["kwh"] < 0, "R3": lambda n: n["kwh"] < 0,
           "E3": lambda n: n["m3"] > 0 and n["kwh"] / n["m3"] < KWH_PER_M3 / 8,
           "E4": lambda n: n["m3"] > 0 and n["kwh"] / n["m3"] > KWH_PER_M3 * 3}.get(rule)
    if not sig:
        return flagged, "flag date"
    start = None
    for n in reversed(ns):  # walk back from tonight while the signature holds
        if sig(n):
            start = n["night"]
        else:
            break
    if start is not None and start == ns[0]["night"]:
        return min(start, flagged), "readings, older than our data"
    return (start or flagged), ("readings" if start else "flag date")


def estimate(m, method, normal, bad):
    if method == "P":
        ok = [n for n in bad if n["m3"] > 0 and 4 <= n["s"] <= 40 and 4 <= n["r"] <= 40 and 1.0 <= n["r"] - n["s"] <= 6]
        if bad and len(ok) == len(bad):
            return sum(1.163 * n["m3"] * (n["r"] - n["s"]) for n in ok) / len(ok), "physics", "high"
    if method == "H":
        recent = normal[-7:]  # up to 7 good nights before the fault
        typ = float(M[m]["typical_kwh_per_night"])
        if len(recent) < 3:
            return None
        if (TONIGHT - recent[-1]["night"]).days > 7:
            return typ, "typical (last good night over 7 days ago)", "low"
        avg = sum(n["kwh"] / n["gap"] for n in recent) / len(recent)
        if not 0.5 * typ <= avg <= 2 * typ:
            return typ, f"typical (own history {avg:.1f} implausible vs typical)", "low"
        return avg, f"own history ({len(recent)} nights)", "medium"
    if method == "W":
        ok = [n for n in bad if n["m3"] > 0]
        if bad and len(ok) == len(bad):
            return sum(n["m3"] * KWH_PER_M3 for n in ok) / len(ok), "water x 2.326", "medium-low"
    if method == "T":
        return float(M[m]["typical_kwh_per_night"]), "typical", "low"
    return None


rows = []
for m, fs in flags.items():
    main = sorted(fs, key=lambda f: SEV[f["severity"]])[0]
    rule, sev = main["rule"], main["severity"]
    grp = group_of.get(m, "single")
    ns = nights(m)
    row = dict(meter=m, unit=main["unit"], rule=rule, sev=sev, group=grp, status=STATUS[sev], note="")
    if rule == "F2" or grp.startswith("catch-up") or (rule == "T3" and grp.startswith("building-wide")):
        row.update(method="none", conf="-", est=None, rec=None, per_night=0.0, n=0, total=0.0, direction="unaffected")
        if rule == "T3" and grp.startswith("building-wide"):
            start = d(main["first_flagged_night"])
            normal = [n for n in ns if n["night"] < start and n["kwh"] > 0]
            bad = [n for n in ns if n["night"] >= start]
            if len(normal) >= 3 and bad:
                drop = sum(n["kwh"] for n in normal) / len(normal) - sum(n["kwh"] for n in bad) / len(bad)
                row["note"] = f"not a bill error; usage down {drop:.1f} kWh/night = AED {drop * TARIFF:.2f}/night less revenue"
        rows.append(row)
        continue
    flagged = d(main["first_flagged_night"])
    start, how = fault_start(m, rule, ns, flagged)
    normal = [n for n in ns if n["night"] < start and n["kwh"] > 0]
    bad = [n for n in ns if n["night"] >= start]
    one_off = rule == "U1"  # R1-R3 now count every night the total was going wrong, from the readings
    if one_off:
        bad = [n for n in ns if n["night"] == TONIGHT]
    got = None
    for meth in ORDER[rule]:
        got = estimate(m, meth, normal, bad)
        if got:
            break
    est, method, conf = got
    rec_nights = [n["kwh"] / n["gap"] for n in bad]
    rec = sum(rec_nights) / len(rec_nights) if rec_nights else 0.0
    if rule in ("R1", "R2", "R3"):
        row["note"] = f"if billed as-is: {rec:+.1f} kWh (AED {rec * TARIFF:+.2f}) credit"
        rec = 0.0  # tonight's use cannot be billed until corrected; the negative figure is a warning, not money
    if one_off:
        n_nights = 1
    elif how == "readings, older than our data" or start <= WINDOW_START + timedelta(days=1):
        n_nights = max(int(main["nights_in_a_row"]), (TONIGHT - start).days + 1)
        row["note"] += f" fault older than our readings: at least {n_nights} nights"
    else:
        n_nights = (TONIGHT - start).days + 1
    if how == "readings" and start != flagged:
        row["note"] += f" fault visible from {start:%d %b}, flagged {flagged:%d %b}"
    per = (est - rec) * TARIFF
    direction = "unaffected" if abs(est - rec) <= BAND * est else ("too low" if est > rec else "too high")
    if direction == "unaffected":
        per = 0.0
    row.update(method=method, conf=conf, est=est, rec=rec, per_night=per, n=n_nights, total=per * n_nights, direction=direction)
    rows.append(row)

if __name__ == "__main__":
    print(f"{'unit':7} {'rule':4} {'group':30} {'method':24} {'est':>6} {'rec':>7} {'AED/n':>7} {'n':>3} {'AED tot':>8} {'dir':10} note")
    for r in sorted(rows, key=lambda r: -abs(r["total"])):
        est = f"{r['est']:.1f}" if r["est"] is not None else "-"
        rec = f"{r['rec']:.1f}" if r["rec"] is not None else "-"
        print(f"{r['unit']:7} {r['rule']:4} {r['group'][:30]:30} {r['method'][:24]:24} {est:>6} {rec:>7} {r['per_night']:7.2f} {r['n']:3} {r['total']:8.2f} {r['direction']:10} {r['note'].strip()}")
    by = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        k = r["group"] if r["group"] != "single" else f"single {r['unit']}"
        by[k][0] += r["per_night"]; by[k][1] += r["total"]; by[k][2] += 1
    print("\nGROUP TOTALS (top 15 by total):")
    for k, (pn, tot, n) in sorted(by.items(), key=lambda kv: -abs(kv[1][1]))[:15]:
        print(f"   {k[:45]:45} {n:3} meters  AED {pn:8.2f}/night  AED {tot:9.2f} so far")
