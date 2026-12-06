"""Part B: grouping, money, causes, the AI fact-check and the review step.

The sample night shows the design works on real data; the made-up meters force the cases that night does not
contain (a meter that does not fit its group, a building-wide pattern on too few floors, no temperature rise...).
"""
from datetime import date

import pytest

from common import config, llm
from part_b import causes, data, grouping, money, review, triage, writer

from .conftest import TONIGHT, meter, night_of


@pytest.fixture(scope="module")
def sample():
    n = data.load(config.DATA_B)
    items = grouping.group(n)
    return n, items, {it.item_id: it for it in items}


# ---------- grouping on the sample night ----------

def test_sample_night_groups(sample):
    n, items, by = sample
    groups = {it.item_id: sorted(n.meters[m].unit for m in it.meters) for it in items if it.kind != "single"}
    assert groups["G-never_commissioned-BLK-C"] == ["C-1008", "C-1310", "C-405", "C-R01"]
    assert groups["G-identical_drop-450_0"] == ["A-1209", "A-404"]
    assert groups["G-catch_up-all"] == ["A-205", "B-505", "D-102"]
    assert len(groups["G-building_wide-BLK-D-T3"]) == 20
    assert len(groups["G-install_batch-BLK-B-T2-20260914"]) == 9          # one group across GW-B3 and GW-B4
    assert len(groups["G-gateway-BLK-E-GW-E3-U2-20261123"]) == 12           # E-605 (GW-E6) stays separate
    assert sum(it.kind == "single" for it in items) == 43
    assert len({m for it in items for m in it.meters}) == len(n.meters) == 93   # every meter in exactly one item


def test_evidence_explains_each_group(sample):
    _, _, by = sample
    assert any("same nights" in e for e in by["G-catch_up-all"].evidence)
    assert any("installed 14 Sep 2026" in e for e in by["G-install_batch-BLK-B-T2-20260914"].evidence)
    assert any("call-out" in e for e in by["G-building_wide-BLK-D-T3"].evidence)


def test_a_meter_matching_two_checks_goes_to_the_higher_priority_one_and_keeps_the_other_as_evidence():
    frozen = [(0, 0, 8.4, 10.7)] * 6
    ms = [meter(f"M{i}", "U2", installed=date(2026, 3, 2 + i), uses=[(30, 13, 7.5, 9.8)] * 7 + frozen) for i in range(3)]
    items = grouping.group(night_of(*ms))          # same gateway AND installed the same week
    assert [i.kind for i in items] == ["install_batch"] and any("same gateway" in a for a in items[0].also_seen)


def test_main_rule_is_the_one_that_explains_the_others(sample):
    n, _, _ = sample
    assert n.meters["MTR-A0702"].main_rule == "R2"   # reset explains "went down"
    assert n.meters["MTR-E0406"].main_rule == "R3"   # negative total explains "went down"


# ---------- grouping on made-up meters ----------

def test_gateway_member_that_started_much_later_is_taken_out():
    frozen = [(0, 0, 8.4, 10.7)] * 6
    normal = [(30, 13, 7.5, 9.8)] * 7
    ms = [meter(f"M{i}", "U2", installed=date(2024, 3 * i + 1, 1), uses=normal + frozen) for i in range(3)]
    late = meter("M9", "U2", installed=date(2025, 6, 1), uses=[(30, 13, 7.5, 9.8)] * 11 + [(0, 0, 8.4, 10.7)] * 2)  # froze 4 nights later
    items = grouping.group(night_of(*ms, late))
    g = next(i for i in items if i.kind == "gateway")
    assert "M9" not in g.meters and any(it.item_id == "S-M9" for it in items)


def test_building_wide_needs_most_floors_not_just_many_meters():
    ms = [meter(f"M{i}", "T3", floor=3 if i < 6 else 4, gateway=f"GW-X{i % 2}", uses=[(30, 13, 16.5, 18.0)] * 13) for i in range(12)]
    items = grouping.group(night_of(*ms))                      # 12% of the building, but only 2 of 10 floors
    assert not any(i.kind == "building_wide" for i in items)


def test_zero_energy_with_no_temperature_rise_is_not_called_never_commissioned():
    empty_flat = meter("M1", "E1", installed=date(2026, 11, 20), first=date(2026, 11, 21), uses=[(0, 6, 7.9, 7.9)] * 6)
    items = grouping.group(night_of(empty_flat))
    assert items[0].kind == "single"


def test_two_meters_installed_the_same_week_are_not_a_batch():
    a = meter("M1", "T2", installed=date(2025, 7, 14), gateway="GW-X1", floor=1)
    b = meter("M2", "T2", installed=date(2025, 7, 16), gateway="GW-X7", floor=7)
    assert all(i.kind == "single" for i in grouping.group(night_of(a, b)))


# ---------- money ----------

def _money(n, by, item_id):
    return money.for_item(by[item_id], n)


def test_negative_reading_is_a_warning_not_ten_thousand_dirhams(sample):
    n, _, by = sample
    mo = _money(n, by, "S-A-702")
    assert 0 < mo.aed_per_night < 20                           # tonight's use only (A-702's raw delta is -20,127 kWh)
    assert "credit" in " ".join(mo.meters[0].notes)


def test_overcharge_is_found_from_the_water_not_from_faulty_history(sample):
    n, _, by = sample
    mo = _money(n, by, "S-E-603")                              # records about 343 kWh for about 17 m3
    assert mo.direction == "too high" and mo.aed_per_night < -100


def test_no_bill_effect_items(sample):
    n, _, by = sample
    assert _money(n, by, "G-catch_up-all").aed_total == 0
    assert _money(n, by, "S-C-807").direction == "unaffected"            # F2
    d = _money(n, by, "G-building_wide-BLK-D-T3")
    assert d.aed_total == 0 and "less revenue" in d.revenue_note        # plant problem: not a billing error


def test_frozen_readings_are_delayed_not_lost(sample):
    n, _, by = sample
    mo = _money(n, by, "G-gateway-BLK-E-GW-E3-U2-20261123")
    assert mo.direction == "too low" and all(any("delayed, not lost" in x for x in mm.notes) for mm in mo.meters)


def test_fault_older_than_our_readings_uses_the_flag_files_count(sample):
    n, _, by = sample
    cr01 = next(x for x in _money(n, by, "G-never_commissioned-BLK-C").meters if x.unit == "C-R01")
    assert cr01.nights == 23 and cr01.nights_text == "at least 23" and cr01.confidence == "high"


def test_stale_history_falls_back_to_typical():
    uses = [(30, 13, 7.5, 9.8)] * 4 + [(30, 13, 7.5, 120.0)] * 9   # last good night 9 days ago
    m = meter("M1", "T1", typical=31.0, first=date(2026, 11, 18), uses=uses)
    n = night_of(m)
    mm = money.for_meter(m, grouping.group(n)[0], n)
    assert mm.method.startswith("typical") and "over 7 days" in mm.method


# ---------- causes ----------

def test_owner_and_urgency(sample):
    n, _, by = sample
    a = {k: causes.assess(by[k], n, money.for_item(by[k], n)) for k in by}
    assert a["G-building_wide-BLK-D-T3"].owner == "plant operator" and a["G-building_wide-BLK-D-T3"].urgency == "high"
    assert a["G-gateway-BLK-E-GW-E3-U2-20261123"].owner == "developer"
    assert a["S-C-807"].confidence == "cannot tell"
    assert a["S-E-603"].urgency == "high"                       # over-billing: refund risk
    assert a["G-install_batch-BLK-B-T2-20260914"].extra_lines == []      # E5 and F2 are explained by T2


def test_an_unexplained_second_problem_gets_its_own_line():
    m = meter("M1", "U2", extra_rules=("T1",))
    n = night_of(m)
    it = grouping.group(n)[0]
    a = causes.assess(it, n, money.for_item(it, n))
    assert {x["rule"] for x in a.extra_lines} == m.rules - {m.main_rule} and len(a.extra_lines) == 1


# ---------- the AI step ----------

FACTS = {"item_id": "S-X", "building": "Block X", "owner": "site team", "urgency": "high", "table_cause": "c", "check": "k",
         "money": {"aed_per_night": 317.13, "aed_so_far": 7623.77, "direction": "too low", "status": ["held"]},
         "meters": [{"meter_id": "MTR-C1008", "unit": "C-1008", "floor": 10, "gateway": "GW-C11"}], "nearby_items": []}


def _out(text):
    return {"cause_judgement": {"cause": "valve stuck open", "why": ""}, "possible_link": None,
            "work_order": {"to": "site team", "title": "t", "what_to_check": text, "where": "", "why_it_matters": "", "urgency": "high"}}


def test_fact_check_catches_invented_meters_and_amounts():
    assert writer.fact_check(_out("Check C-1008 (GW-C11): AED 7,623.77 so far, 317.13 a night."), FACTS) == []
    problems = writer.fact_check(_out("Also check C-1405 on GW-C99; about AED 300 a night."), FACTS)
    assert "mentions C-1405, not in the facts" in problems and "mentions GW-C99, not in the facts" in problems
    assert any("300" in p for p in problems)                    # rounded money is rejected too


def test_ai_unavailable_gives_a_template_work_order():
    llm.simulate_outage.add("openrouter")
    out = writer.write({**FACTS, "item_type": "single meter", "rule": "E1", "confidence": "high", "also_owner": "",
                        "urgency_reason": "", "extra_problems": [], "evidence": []})
    assert out["source"] == "template" and out["work_order"]["to"] == "site team" and "AI unavailable" in out["rejected"][0]


def test_full_run_from_replays_and_the_ranking():
    r = triage.run(config.DATA_B)
    c = r["counts"]
    assert (c["flags"], c["meters"], c["items"], c["groups"], c["singles"]) == (113, 93, 49, 6, 43)
    assert c["ai_written"] >= 45                                     # the rest fell back to templates, each with a reason
    assert all(x["rejected"] for x in r["items"] if x["work_order_source"] == "template")
    top = [x["item_id"] for x in r["items"][:3]]
    assert top == ["G-never_commissioned-BLK-C", "S-A-R02", "S-E-603"]
    assert all(x["money"]["direction"] == "unaffected" for x in r["items"][-r["totals"]["no_bill_effect_items"]:])
    assert all(x["work_order"]["to"] == x["owner"] for x in r["items"])     # the AI cannot change the owner
    assert (review.night_dir(r["night"]) / "morning_summary.md").exists()


# ---------- review ----------

def test_review_decisions_and_export():
    r = triage.run(config.DATA_B)
    night = r["night"]
    with pytest.raises(review.ReviewError, match="why"):
        review.decide(night, "S-E-603", "reject", "asha")
    review.decide(night, "G-never_commissioned-BLK-C", "approve", "asha")
    edited = review.decide(night, "S-E-603", "edit", "asha", {"what_to_check": "Check MTR-Z1 and refund AED 999.99"})
    assert any("MTR-Z1" in w for w in edited["warnings"])        # saved, but the reviewer is warned
    review.decide(night, "S-B-701", "reject", "asha", note="already fixed yesterday")
    out = review.export_approved(night)
    assert sum(len(v) for v in out["work_orders"].values()) == 2 and "not sent" in out["note"]
    assert review.load_decisions(night)["S-B-701"]["status"] == "rejected"


def test_same_gateway_does_not_link_mechanical_faults():
    a = meter("M1", "F2", installed=date(2024, 1, 1), first=date(2026, 11, 22), uses=[(1, 4, 7.9, 8.0)] * 13)
    b = meter("M2", "F2", installed=date(2025, 6, 1), first=date(2026, 11, 23), uses=[(1, 4, 7.9, 8.0)] * 13)
    assert all(i.kind == "single" for i in grouping.group(night_of(a, b)))   # two stuck valves, not one gateway fault


# ---------- second review: fixes ----------

def test_approve_with_changed_text_is_recorded_as_an_edit_with_warnings():
    night = triage.run(config.DATA_B)["night"]
    out = review.decide(night, "S-E-603", "approve", "asha", {"what_to_check": "over-billed by AED 9,999 since 2019 on MTR-Z9999"})
    assert out["action"] == "edit" and out["status"] == "approved (edited)" and out["warnings"]
    same = review.decide(night, "S-B-701", "approve", "asha", None)
    assert same["action"] == "approve"


def test_headline_separates_lost_held_delayed_and_overbilled():
    t = triage.run(config.DATA_B)["totals"]
    assert t["lost_unless_checked"][0] > 0 and t["held_or_estimated"][0] > 0 and t["delayed_frozen"][0] > 0
    assert t["delayed_frozen"][0] > 200            # Block E's frozen gateway is delayed money, not lost revenue


def test_spike_that_matches_physics_is_not_called_overbilling(sample):
    n, _, by = sample
    for item_id in ("S-A-110", "S-C-1602", "S-D-708"):
        mo = money.for_item(by[item_id], n)
        a = causes.assess(by[item_id], n, mo)
        assert mo.direction == "unaffected" and "likely correct" in a.cause and a.urgency != "high"


def test_urgent_items_without_bill_effect_are_listed_first():
    r = triage.run(config.DATA_B)
    assert r["urgent_no_bill_effect"] == ["G-building_wide-BLK-D-T3"]
    md = (review.night_dir(r["night"]) / "morning_summary.md").read_text()
    assert "Urgent, but no effect on the bill" in md and "(plant operator). Residents" in md


def test_patterns_find_the_fixed_value_and_the_floor_cluster():
    r = triage.run(config.DATA_B)
    texts = " ".join(p["text"] for p in r["patterns"])
    assert "exactly +8.0 C" in texts and "B-701" in texts and "E-603" in texts
    assert "A-802 (2 nights so far)" in texts                       # joins the established -0.8 C value
    assert "floors 7-8" in texts and all(u in texts for u in ("C-706", "C-711", "C-807", "C-810", "C-811"))
    assert not any("E-302" in p["text"] for p in r["patterns"])   # frozen readings are not a "fixed value" pattern


def test_titles_use_the_same_start_as_the_money():
    r = triage.run(config.DATA_B)
    a = next(x for x in r["items"] if x["item_id"] == "S-A-R02")
    assert "since at least" in a["summary"]


def test_night_must_be_a_date():
    with pytest.raises(review.ReviewError, match="date"):
        review.night_dir("../../etc")


# ---------- third review: fixes ----------

def test_a_cheap_high_flag_does_not_hide_a_costly_fault():
    """The reviewer's case: a meter under-recording for a week (E3) gets one extra High flag (T1) tonight."""
    uses = [(36, 15, 7.5, 9.8)] * 6 + [(4, 15, 7.5, 9.8)] * 6 + [(4, 15, 7.5, 120.0)]
    m = meter("M1", "E3", severity="Medium", first=date(2026, 11, 21), nights_in_a_row=6, uses=uses, typical=36.0)
    m.flags.append({**m.flags[0], "rule": "T1", "severity": "High", "first_flagged_night": TONIGHT.isoformat(), "nights_in_a_row": "1"})
    n = night_of(m)
    r_items = grouping.group(n)
    mo = money.for_item(r_items[0], n)
    assert m.main_rule == "T1" and mo.meters[0].rule == "E3" and mo.aed_total > 100     # money from the costlier fault
    r_items[0].rule = mo.meters[0].rule                                                    # as triage does for singles
    a = causes.assess(r_items[0], n, mo)
    assert [x["rule"] for x in a.extra_lines] == ["T1"]                                   # the sensor is still in the work order
    wo = writer.template({"item_id": "S-M1", "building": "Block X", "owner": a.owner, "also_owner": a.also_owner, "urgency": a.urgency,
                          "table_cause": a.cause, "check": a.check, "extra_problems": a.extra_lines,
                          "money": {"aed_per_night": mo.aed_per_night, "aed_so_far": mo.aed_total, "direction": mo.direction, "status": []},
                          "meters": [{"unit": "M1", "floor": 3, "gateway": "GW-X3", "meter_id": "M1"}]})
    assert "T1" in wo["what_to_check"]


def test_hold_before_billing_lists_the_credits():
    r = triage.run(config.DATA_B)
    hold = {h["item_id"]: h["credit_if_billed_aed"] for h in r["hold_before_billing"]}
    assert hold["S-A-702"] == -10063.7 and hold["S-E-406"] == -2626.85 and hold["G-identical_drop-450_0"] == -450.0
    assert r["hold_before_billing"][0]["item_id"] == "S-A-702"                  # largest credit first


def test_held_bills_that_look_fine_are_listed_for_release_not_counted():
    r = triage.run(config.DATA_B)
    rel = {x["unit"]: x for x in r["release_after_check"]}
    assert "A-107" in rel and rel["A-107"]["rule"] == "T1"
    a107 = next(x for x in r["items"] if x["item_id"] == "S-A-107")
    assert a107["money"]["aed_per_night"] == 0                                 # option B: no wrong energy, no money


def test_fixed_value_across_buildings_adds_the_developer():
    r = triage.run(config.DATA_B)
    a105 = next(x for x in r["items"] if x["item_id"] == "S-A-105")
    assert "developer" in a105["also_owner"] and "G-install_batch-BLK-B-T2-20260914" in [n["item_id"] for n in a105["nearby_items"]]


def test_one_late_meter_does_not_break_a_batch():
    frozen_late = [(30, 13, 7.5, 9.8)] * 12 + [(13, 13, 7.5, 6.7)]
    early = [(30, 13, 7.5, 9.8)] * 7 + [(13, 13, 7.5, 6.7)] * 6
    ms = [meter(f"M{i}", "T2", installed=date(2026, 9, 14 + i), gateway=f"GW-X{i}", floor=i + 1, uses=early) for i in range(3)]
    late = meter("M9", "T2", installed=date(2026, 9, 15), gateway="GW-X9", floor=9, uses=frozen_late)
    items = grouping.group(night_of(*ms, late))
    batch = [i for i in items if i.kind == "install_batch"]
    assert len(batch) == 1 and sorted(batch[0].meters) == ["M0", "M1", "M2"]


def test_two_sensor_failures_behind_one_gateway_are_not_a_gateway_fault():
    a = meter("M1", "T1", installed=date(2024, 1, 1), uses=[(30, 13, 7.5, 120.0)] * 13)
    b = meter("M2", "T1", installed=date(2025, 6, 1), uses=[(30, 13, 7.5, 120.0)] * 13)
    assert all(i.kind == "single" for i in grouping.group(night_of(a, b)))



# ---------- fourth review: a negative night next to another fault ----------

def _r3_night():
    """A long-running E3 under-recording meter whose total also went negative tonight (R3)."""
    uses = [(42, 165, 8.0, 9.0)] * 12 + [(-50816, 165, 8.0, 9.0)]
    m = meter("M1", "E3", severity="Medium", first=date(2026, 11, 19), nights_in_a_row=8, uses=uses, typical=420.0)
    m.flags.append({**m.flags[0], "rule": "R3", "severity": "High", "first_flagged_night": TONIGHT.isoformat(), "nights_in_a_row": "1"})
    return m, night_of(m)


def test_a_negative_night_does_not_inflate_another_faults_money():
    m, n = _r3_night()
    mo = money.for_item(grouping.group(n)[0], n)
    best = mo.meters[0]
    assert best.rule == "E3" and 150 < best.aed_per_night < 200            # not thousands a night
    assert best.credit_if_billed_aed < -20000                               # the credit is still known for the hold list


def test_a_problem_for_another_team_gets_its_own_work_order(monkeypatch):
    m, n = _r3_night()
    monkeypatch.setattr(triage.data, "load", lambda folder: n)
    r = triage.run(config.DATA_B)
    ids = [x["item_id"] for x in r["items"]]
    assert ids == ["S-M1", "S-M1+developer"]                                # parent, then the developer's part
    parent, second = r["items"]
    assert parent["work_order"]["to"] == "site team" and second["work_order"]["to"] == "developer"
    assert second["money"]["aed_so_far"] == 0                               # its money stays in the parent
    assert "running total is negative" in parent["summary"]
    assert r["hold_before_billing"][0]["item_id"] == "S-M1"
