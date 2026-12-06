"""The tool must work on any night's files with the same columns, not just the sample. This builds a deliberately
different night from the sample: dates shifted, new building / gateway / meter / unit naming, another tariff, no
call-outs file, one flagged meter missing from meters.csv and one with no readings."""
import csv
import json
import shutil
from datetime import date, timedelta

import pytest

from common import config
from part_b import data, triage, writer

SHIFT = timedelta(days=40)


def _rename(v: str) -> str:
    for a, b in (("MTR-", "M"), ("GW-", "GWY_"), ("BLK-", "TOWER_")):
        v = v.replace(a, b)
    return v


@pytest.fixture
def other_night(tmp_path):
    src, dst = config.DATA_B, tmp_path / "night"
    dst.mkdir()

    def rewrite(name, fix, drop=lambda r: False):
        rows = list(csv.DictReader(open(src / name)))
        rows = [fix(dict(r)) for r in rows if not drop(r)]
        with open(dst / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    def shift(r):
        for k in ("night", "first_flagged_night", "installed"):
            if r.get(k):
                r[k] = (date.fromisoformat(r[k]) + SHIFT).isoformat()
        for k in ("meter_id", "gateway_id", "building_id"):
            if r.get(k):
                r[k] = _rename(r[k])
        if r.get("unit"):
            r["unit"] = "U" + r["unit"]               # A-1209 -> UA-1209
        return r

    rewrite("reading_flag.csv", shift)
    rewrite("readings_last14.csv", shift, drop=lambda r: r["meter_id"] == "MTR-A0406")      # no readings at all
    rewrite("meters.csv", shift, drop=lambda r: r["meter_id"] == "MTR-C0807")               # missing from meters.csv
    rewrite("buildings.csv", shift)
    (dst / "tariff_EXAMPLE.json").write_text(json.dumps(
        {"cooling_tariff_per_kwh": 0.65, "conversion_constant": 1.2, "typical_kwh_per_m3": 2.4}))
    return dst                                                                              # no building_callouts.csv


def test_another_nights_dump_runs_end_to_end(other_night):
    n = data.load(other_night)
    assert n.night == date(2027, 1, 5) and n.tariff_per_kwh == 0.65
    assert any("not in meters.csv" in x for x in n.data_notes) and any("no readings" in x for x in n.data_notes)
    r = triage.run(other_night)
    assert (r["counts"]["meters"], r["counts"]["groups"]) == (93, 6)          # same structure found under new names
    top = r["items"][0]
    assert top["kind"] == "never_commissioned" and top["building"] == "Block C"
    assert "1.2 x water" in " ".join(top["money"]["methods"])               # physics uses this night's constant
    no_readings = next(x for x in r["items"] if x["meters"][0]["meter_id"] == "MA0406")
    assert no_readings["money"]["aed_per_night"] == 0                        # no invented money
    assert any("Problems in tonight's files" in line for line in (config.RUNS / "partB" / "2027-01-05" / "morning_summary.md").read_text().splitlines())


def test_hold_wording_in_the_code_written_work_order(other_night):
    r = triage.run(other_night)                                              # replay misses on a new night: templates
    a702 = next(x for x in r["items"] if x["item_id"] == "S-UA-702")
    assert a702["work_order_source"] == "template"
    assert a702["work_order"]["why_it_matters"].startswith("Hold this bill: billed as-is, the resident gets a credit of AED")


def test_fact_check_catches_invented_ids_in_any_naming_scheme():
    facts = {"meters": [{"meter_id": "M004417", "unit": "T2-1203", "gateway": "GWY_N4"}], "money": {"aed_per_night": 12.5}}
    ok = {"cause_judgement": {"why": ""}, "possible_link": None,
          "work_order": {"what_to_check": "Check M004417 (T2-1203) on GWY_N4", "to": "", "title": "", "where": "", "why_it_matters": "AED 12.5", "urgency": ""}}
    assert writer.fact_check(ok, facts) == []
    bad = json.loads(json.dumps(ok))
    bad["work_order"]["what_to_check"] = "Check M009999 and T2-1405"
    assert {"mentions M009999, not in the facts", "mentions T2-1405, not in the facts"} <= set(writer.fact_check(bad, facts))


def test_template_money_reads_as_plain_text():
    facts = {"owner": "site team", "building": "Block X", "table_cause": "c", "check": "k", "urgency": "high",
             "credit_if_billed_aed": -10063.7, "meters": [{"unit": "X-1", "floor": 1, "gateway": "G", "meter_id": "M1"}],
             "money": {"aed_per_night": 1234.5, "aed_so_far": 25388.7, "direction": "lost",
                       "status": ["billed as recorded unless checked", "held"]}}
    why = writer.template(facts)["why_it_matters"]
    assert why == ("Hold this bill: billed as-is, the resident gets a credit of AED 10,063.70. Lost: AED 1,234.50 a night, "
                   "AED 25,388.70 so far (billed as recorded unless checked; held).")
