"""The 7 visible scenarios end to end, from recorded model replies (replays/), so they run without keys or network."""
import json

import pytest

from common import config
from part_a import guard, run_scenarios, store


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Run all 7 in order once (ticket numbers must match the recording), keyed by scenario id."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("scen")
    mp.setattr(config, "LLM_MODE", "replay")
    mp.setattr(config, "RUNS", tmp)
    mp.setenv("CHS_NOW", "2026-12-03T10:30:00+04:00")
    store.connect(str(tmp / "scen.sqlite"))
    scenarios = json.loads((config.DATA_A / "scenarios_visible.json").read_text())["scenarios"]
    followups = json.loads(run_scenarios.FOLLOWUPS.read_text())
    out = {s["id"]: run_scenarios.run(s, followups.get(s["id"], [])) for s in scenarios}
    mp.undo()
    return out


def replies(r):
    return [t["assistant"] for t in r["turns"]]


def test_every_reply_passes_the_promise_filter(results):
    for r in results.values():
        for a in replies(r):
            assert not guard.check_assistant_message(a["reply"], a["reply_en"]), (r["id"], a["reply_en"])


def test_s1_complete_english_message_goes_straight_to_review(results):
    t = results["S1"]["ticket"]
    assert len(results["S1"]["turns"]) == 1
    assert (t["status"], t["machine_serial"], t["machine_match"], t["error_codes"]) == \
        ("pending_dispatcher_review", "VRF-HD-4410", "confirmed_by_customer", ["E4"])
    assert t["customer_requested_time"] is None  # "patients from 2pm" is context, not a booking request


def test_s2_offers_the_two_units_by_location_in_arabic(results):
    first = replies(results["S2"])[0]
    assert "Shop floor" in first["reply_en"] and "Kitchen" in first["reply_en"]
    assert any("؀" <= ch <= "ۿ" for ch in first["reply"])
    assert results["S2"]["ticket"]["machine_serial"] == "SPL-SB-1289"


def test_s3_photo_serial_is_cold_room_2_and_not_the_open_ticket(results):
    t = results["S3"]["ticket"]
    assert (t["machine_serial"], t["machine_match"], t["urgency_suggested"], t["status"]) == \
        ("CR-MD-6603", "matched_from_photo", "P1", "escalated_to_human_now")
    assert t["duplicate_of"] is None  # TCK-24071 is for CR-MD-6602
    assert t["customer_language"] == "hi" and t["attachments"][0]["transcript_original"]


def test_s4_requested_time_is_recorded_not_promised(results):
    t = results["S4"]["ticket"]
    assert t["customer_requested_time"] and t["customer_language"] == "ur"
    assert "A12" in t["error_codes"] and t["machine_serial"] == "SC-LT-51231"
    assert "not a confirmed booking" in replies(results["S4"])[-1]["reply_en"]


def test_s5_unknown_number_reveals_nothing_and_needs_a_call_back(results):
    t = results["S5"]["ticket"]
    assert t["customer_verified"] is False and t["customer_id"] is None and t["site_id"] is None
    assert t["contract_level_on_record"] is None
    assert "call you back" in replies(results["S5"])[-1]["reply_en"]
    asked = [a["reply_en"] for a in replies(results["S5"])]
    assert len(asked) == len(set(asked))  # never the same question twice


def test_s6_unclear_voice_note_asks_to_resend_in_hindi(results):
    first = replies(results["S6"])[0]
    assert first["reply_kind"] == "resend"
    assert any("ऀ" <= ch <= "ॿ" for ch in first["reply"])  # record says Hindi


def test_s7_replies_in_arabic_and_flags_the_open_ticket(results):
    t = results["S7"]["ticket"]
    assert t["customer_language"] == "ar"  # record says English
    assert t["duplicate_of"] == "TCK-24066" and t["machine_serial"] == "PAC-SF-3310"
