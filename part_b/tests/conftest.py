from datetime import date, timedelta

import pytest

from common import config, llm
from part_b.data import Meter, Night, NightUse


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """Replay mode (no network, no keys) and a private runs folder for every test."""
    monkeypatch.setattr(config, "LLM_MODE", "replay")
    monkeypatch.setattr(config, "RUNS", tmp_path)
    llm.simulate_outage.clear()


TONIGHT = date(2026, 11, 26)


def meter(mid, rule, *, building="BLK-X", floor=3, gateway="GW-X3", installed=date(2025, 1, 1), typical=30.0,
          severity="High", first=None, nights_in_a_row=1, uses=None, extra_rules=()):
    """A made-up flagged meter. `uses`: list of (kwh, m3, supply, return) for consecutive nights ending tonight."""
    uses = uses or [(30, 13, 7.5, 9.8)] * 13
    start = TONIGHT - timedelta(days=len(uses) - 1)
    flags = [{"flag_id": f"F-{mid}-{r}", "rule": r, "severity": severity, "first_flagged_night": (first or TONIGHT).isoformat(),
              "nights_in_a_row": str(nights_in_a_row), "unit": mid, "message": ""} for r in (rule, *extra_rules)]
    m = Meter(mid, mid, building, floor, gateway, "apartment", installed, typical, flags=flags)
    prev = None
    for i, (kwh, m3, s, r) in enumerate(uses):
        cur = (kwh, m3, s, r)
        m.uses.append(NightUse(start + timedelta(days=i), kwh, m3, s, r, 0.8, 1, cur == prev and kwh == 0 and m3 == 0))
        prev = cur
    return m


def night_of(*meters, buildings=None):
    buildings = buildings or {"BLK-X": {"building_id": "BLK-X", "building_name": "Block X", "floors": "10", "meters_checked": "100"}}
    return Night(TONIGHT, {m.meter_id: m for m in meters}, buildings, [], {"cooling_tariff_per_kwh": 0.5, "typical_kwh_per_m3": 2.326},
                 sum(len(m.flags) for m in meters), TONIGHT - timedelta(days=13))
