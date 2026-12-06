"""How good is the simple estimate? Hide each healthy night before a meter's fault, estimate it as the average of up
to 7 healthy nights before it (at least 3), and measure the error. Used for the range quoted in PART_B_DESIGN_NOTE.pdf.

Stuck-valve meters (F2) are left out: their readings have no clear fault signature, so the fault start falls back to the
flag date, and the 2 nights between the valve sticking and the flag (about 0.5 kWh against 45) would count as "healthy"
and show up as 5,000%+ misses. With them in: 483 nights, median 6.2%, 90% within 13.8%.

    .venv/bin/python -m eval.estimate_backtest [path/to/night]
"""
import sys
from pathlib import Path

from common import config
from part_b import data
from part_b.faults import fault_start


def main(folder: Path) -> None:
    n = data.load(folder)
    errs, meters = [], 0
    for m in n.meters.values():
        if m.main_rule == "F2":
            continue
        start, _ = fault_start(m)
        good = [u for u in m.uses if u.night < start and u.kwh > 0 and not u.frozen]
        if len(good) > 3:
            meters += 1
        for i in range(3, len(good)):
            prior = good[max(0, i - 7):i]
            est = sum(u.kwh for u in prior) / len(prior)
            errs.append(abs(est - good[i].kwh) / good[i].kwh)
    a = sorted(errs)
    q = lambda p: a[int(p * (len(a) - 1))]  # noqa: E731
    print(f"{len(a)} hidden healthy nights on {meters} meters: median error {q(.5):.1%}, "
          f"80% within {q(.8):.1%}, 90% within {q(.9):.1%}, 95% within {q(.95):.1%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATA_B)
