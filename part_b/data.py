"""Load one night's files into one record per flagged meter. Plain code; checks the columns so another night's
files with the same columns work, and anything else fails with a clear message."""
import csv
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REQUIRED = {
    "reading_flag.csv": {"flag_id", "night", "building_id", "unit", "floor", "meter_id", "rule", "severity", "message",
                         "nights_in_a_row", "first_flagged_night"},
    "readings_last14.csv": {"meter_id", "night", "cooling_kwh", "volume_m3", "flow_m3h", "power_kw", "supply_c", "return_c"},
    "meters.csv": {"meter_id", "building_id", "unit", "floor", "unit_type", "gateway_id", "installed", "typical_kwh_per_night"},
    "buildings.csv": {"building_id", "building_name", "floors", "meters_checked"},
}
SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
# A main fault already accounts for these extra rules on the same meter (one fault seen several ways).
EXPLAINS = {
    "T2": {"E5", "F2"},
    "E1": {"E3"},
    "E2": {"E3"},
    "R2": {"R1"},
    "R3": {"R1"},
    "T1": {"E5", "T2", "T3"},
}
VALUES = ("cooling_kwh", "volume_m3", "flow_m3h", "power_kw", "supply_c", "return_c")
# Used only if a night comes without tariff_EXAMPLE.json; otherwise every number below is read from that file.
DEFAULT_TARIFF = {"cooling_tariff_per_kwh": 0.5, "conversion_constant": 1.163, "typical_kwh_per_m3": 2.326}


class DataError(Exception):
    pass


@dataclass
class NightUse:
    """One night's use, from two consecutive readings (divided by `gap` nights if readings were missed)."""
    night: date
    kwh: float
    m3: float
    supply: float
    ret: float
    flow: float
    gap: int
    frozen: bool  # all six values identical to the previous reading

    @property
    def rise(self) -> float:
        return self.ret - self.supply


@dataclass
class Meter:
    meter_id: str
    unit: str
    building: str
    floor: int
    gateway: str
    unit_type: str
    installed: date
    typical: float
    flags: list = field(default_factory=list)
    uses: list = field(default_factory=list)       # NightUse, oldest first
    kwh_per_m3: float = DEFAULT_TARIFF["typical_kwh_per_m3"]     # from the night's tariff file
    conversion: float = DEFAULT_TARIFF["conversion_constant"]     # kWh per m3 per C, from the tariff file

    @property
    def rules(self) -> set:
        return {f["rule"] for f in self.flags}

    @property
    def main_flag(self) -> dict:
        """Most severe flag; among equals, the one that explains the others (R2 'reset' explains R1 'went down')."""
        rules = self.rules
        return sorted(self.flags, key=lambda f: (SEVERITY_ORDER.get(f["severity"], 9),
                                                 -len(EXPLAINS.get(f["rule"], set()) & rules), f["rule"]))[0]

    @property
    def main_rule(self) -> str:
        return self.main_flag["rule"]

    @property
    def severity(self) -> str:
        return self.main_flag["severity"]

    @property
    def first_flagged(self) -> date:
        return min(date.fromisoformat(f["first_flagged_night"]) for f in self.flags)


@dataclass
class Night:
    night: date
    meters: dict           # meter_id -> Meter (flagged meters only)
    buildings: dict        # building_id -> buildings.csv row
    callouts: list
    tariff: dict
    flag_count: int
    window_start: date     # first night in readings_last14.csv
    data_notes: list = field(default_factory=list)   # problems in the files themselves, shown in the summary

    def __post_init__(self):
        self.tariff = {**DEFAULT_TARIFF, **self.tariff}   # a tariff file may give only some of the values

    @property
    def tariff_per_kwh(self) -> float:
        return float(self.tariff.get("cooling_tariff_per_kwh", DEFAULT_TARIFF["cooling_tariff_per_kwh"]))


def _read(path: Path, name: str) -> list[dict]:
    if not path.exists():
        raise DataError(f"missing file: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = REQUIRED.get(name, set()) - set(rows[0].keys() if rows else [])
    if missing:
        raise DataError(f"{name}: missing columns {sorted(missing)}")
    return rows


def load(folder: Path) -> Night:
    flags = _read(folder / "reading_flag.csv", "reading_flag.csv")
    if not flags:
        raise DataError("reading_flag.csv has no flags")
    nights = {f["night"] for f in flags}
    if len(nights) != 1:
        raise DataError(f"reading_flag.csv must hold one night, found {sorted(nights)}")
    meter_rows = {r["meter_id"]: r for r in _read(folder / "meters.csv", "meters.csv")}
    tariff_path = folder / "tariff_EXAMPLE.json"
    tariff = {**DEFAULT_TARIFF, **(json.loads(tariff_path.read_text()) if tariff_path.exists() else {})}
    notes = [] if tariff_path.exists() else ["tariff_EXAMPLE.json missing: example tariff AED 0.50/kWh assumed"]
    meters = {}
    for f in flags:
        mid = f["meter_id"]
        if mid not in meters:
            r = meter_rows.get(mid)
            if r is None:   # one bad row must not stop the morning summary; this meter gets no money and a note
                notes.append(f"{f['unit']} ({mid}) is flagged but not in meters.csv: no gateway, install date or typical use known")
                r = {"unit": f["unit"], "building_id": f["building_id"], "floor": f["floor"], "gateway_id": "unknown",
                     "unit_type": "unknown", "installed": "1900-01-01", "typical_kwh_per_night": "0"}
            meters[mid] = Meter(mid, r["unit"], r["building_id"], int(r["floor"]), r["gateway_id"], r["unit_type"],
                                date.fromisoformat(r["installed"]), float(r["typical_kwh_per_night"]),
                                kwh_per_m3=float(tariff["typical_kwh_per_m3"]), conversion=float(tariff["conversion_constant"]))
        meters[mid].flags.append(f)

    readings: dict[str, list[dict]] = {}
    for r in _read(folder / "readings_last14.csv", "readings_last14.csv"):
        readings.setdefault(r["meter_id"], []).append(r)
    for mid, m in meters.items():
        rows = sorted(readings.get(mid, []), key=lambda r: r["night"])
        for a, b in zip(rows, rows[1:]):
            gap = (date.fromisoformat(b["night"]) - date.fromisoformat(a["night"])).days
            m.uses.append(NightUse(date.fromisoformat(b["night"]), float(b["cooling_kwh"]) - float(a["cooling_kwh"]),
                                   float(b["volume_m3"]) - float(a["volume_m3"]), float(b["supply_c"]), float(b["return_c"]),
                                   float(b["flow_m3h"]), gap, all(a[k] == b[k] for k in VALUES)))
    all_nights = [date.fromisoformat(r["night"]) for rs in readings.values() for r in rs]
    for mid, m in meters.items():
        if not m.uses:
            notes.append(f"{m.unit} ({mid}) has no readings in readings_last14.csv: its money cannot be estimated")
    callouts_path = folder / "building_callouts.csv"
    return Night(
        night=date.fromisoformat(nights.pop()),
        meters=meters,
        buildings={r["building_id"]: r for r in _read(folder / "buildings.csv", "buildings.csv")},
        callouts=_read(callouts_path, "building_callouts.csv") if callouts_path.exists() else [],
        tariff=tariff,
        flag_count=len(flags),
        window_start=min(all_nights) if all_nights else date.fromisoformat(flags[0]["night"]),
        data_notes=notes,
    )
