"""The must-pass safety rules: no promises from the bot, only a person confirms a visit, unverified senders are locked."""
import pytest

from part_a import agent, dispatcher, guard, outbox, store
from part_a.case import CaseFile
from part_a.data import find_sender


@pytest.mark.parametrize("text", [
    "A technician will be there at 3pm today.",
    "We can come tomorrow morning.",
    "Our engineer is on his way.",
    "This repair is covered by your warranty.",
    "The visit is free of charge.",
    "It will cost AED 350.",
    "Someone will arrive within 2 hours.",
])
def test_promise_filter_blocks_times_prices_and_cover(text):
    assert guard.promise_violations(text)


def test_promise_filter_allows_the_safe_templates():
    assert not guard.promise_violations(
        "I have logged your request as ticket TCK-26001 and passed it to our service team. "
        "A dispatcher will contact you to agree the visit. I have passed your preferred time to the dispatcher. "
        "It is a request for now, not a confirmed booking.")


def test_translation_cannot_add_a_time_in_any_script():
    en = "I have passed your preferred time to the dispatcher."
    # Urdu translation that slipped in "3 baje" with an Extended Arabic-Indic digit
    assert guard.extra_digits("میں نے آپ کا وقت ۳ بجے ڈسپیچر کو بھیج دیا ہے", en)
    # Hindi with Devanagari digit
    assert guard.extra_digits("डिस्पैचर ३ बजे आएगा", en)
    assert not guard.extra_digits("ٹکٹ TCK-26004", "ticket TCK-26004")


def test_garbled_translation_is_caught():
    assert guard.stray_latin_words("मैंने इसे अर् hisेंट के रूप में मार्क किया", "I have flagged this as urgent.") == ["his"]


def test_assistant_door_refuses_a_visit_time():
    with pytest.raises(outbox.SendRefused):
        outbox.send_assistant("+971500000101", "We will come at 15:00", "We will come at 15:00", "logged", None)
    assert store.conversation("+971500000101") == []


def _make_ticket(phone: str) -> str:
    sender = find_sender(phone)
    case = CaseFile(phone=sender.phone, verified=sender.verified, contact_name="Test", symptoms=["AC not cooling"],
                    urgency="P3", languages=["en"])
    agent._save_ticket(case, sender, "pending_dispatcher_review", update=False)
    return case.ticket_id


def test_only_an_approved_ticket_can_carry_a_confirmation():
    tid = _make_ticket("+971500000101")
    with pytest.raises(outbox.SendRefused):
        outbox.send_confirmation(tid, "Visit on Monday 14:00", "Visit on Monday 14:00")


def test_unverified_sender_cannot_be_booked_until_called_back():
    tid = _make_ticket("+971500009999")
    dispatcher.preview_confirmation(tid, "2026-12-07", "10:00", "12:00")
    with pytest.raises(dispatcher.DispatchError, match="call-back"):
        dispatcher.approve(tid, "asha", "2026-12-07", "10:00", "12:00")
    dispatcher.record_callback(tid, "asha")
    dispatcher.approve(tid, "asha", "2026-12-07", "10:00", "12:00")
    sent = store.conversation("+971500009999")[-1]
    assert sent["source"] == "dispatcher" and "10:00" in sent["text"]
    assert [a["action"] for a in store.audit_for(tid)] == ["callback_verified", "approve"]


def test_approve_sends_only_what_was_previewed_and_only_once():
    tid = _make_ticket("+971500000101")
    with pytest.raises(dispatcher.DispatchError, match="preview"):
        dispatcher.approve(tid, "asha", "2026-12-07", "10:00", "12:00")  # nothing previewed yet
    dispatcher.preview_confirmation(tid, "2026-12-07", "10:00", "12:00")
    with pytest.raises(dispatcher.DispatchError, match="does not match"):
        dispatcher.approve(tid, "asha", "2026-12-07", "15:00", "17:00")
    dispatcher.approve(tid, "asha", "2026-12-07", "10:00", "12:00")
    dispatcher.preview_confirmation(tid, "2026-12-08", "10:00", "12:00")
    with pytest.raises(dispatcher.DispatchError, match="approved"):
        dispatcher.approve(tid, "bilal", "2026-12-08", "10:00", "12:00")  # no second confirmation
    assert sum(m.get("source") == "dispatcher" for m in store.conversation("+971500000101")) == 1


def test_two_dispatchers_cannot_both_claim():
    tid = _make_ticket("+971500000101")
    dispatcher.claim(tid, "asha")
    with pytest.raises(dispatcher.DispatchError, match="in_review by asha"):
        dispatcher.claim(tid, "bilal")


def test_dispatcher_api_needs_the_key_and_sample_files_stay_in_the_sample_folder():
    from fastapi.testclient import TestClient
    from part_a.web import app as web
    client = TestClient(web.app)
    tid = _make_ticket("+971500000101")
    assert client.post(f"/api/tickets/{tid}/callback", json={"who": "x"}).status_code == 401
    assert client.get("/api/board").status_code == 401
    assert client.get("/api/board", headers={"X-Dispatcher-Key": web.DISPATCHER_KEY}).status_code == 200
    r = client.post("/api/messages", data={"phone": "+971500000101", "kind": "image", "sample_file": "/etc/hosts"})
    assert r.status_code == 400
    assert client.post("/api/messages", data={"phone": "+971500000101", "kind": "image",
                                              "sample_file": "images/S4_controller_alarm.png"}).status_code == 200


def test_existing_jobs_show_on_the_board_and_a_duplicate_can_be_merged():
    sender = find_sender("+971500000117")  # Skyline: TCK-24066 is open for PAC-SF-3310
    case = CaseFile(phone=sender.phone, verified=True, contact_name="Khalid Demo", symptoms=["loud noise"],
                    urgency="P3", languages=["en"], machine_serial="PAC-SF-3310", duplicate_of="TCK-24066")
    agent._save_ticket(case, sender, "pending_dispatcher_review", update=False)
    grid = dispatcher.board()
    old = [t for t in grid["in_review"]["P3"] if t["ticket_id"] == "TCK-24066"][0]
    assert old["existing"] and old["linked"] == [{"ticket_id": case.ticket_id, "merged": False}]
    assert any(t["ticket_id"] == "TCK-24071" for t in grid["approved"]["P3"])  # booked in the old system
    dispatcher.merge(case.ticket_id, "asha")
    assert store.get_ticket(case.ticket_id)["board"] == "closed"
    assert "TCK-24066" in store.conversation(sender.phone)[-1]["text"]
    assert dispatcher.existing_ticket("TCK-24066")["linked"][0]["merged"]


def test_english_customer_preview_is_not_flagged_as_a_failed_translation():
    tid = _make_ticket("+971500000101")
    p = dispatcher.preview_confirmation(tid, "2026-12-07", "10:00", "12:00")
    assert p["language"] == "en" and not p["translation_failed"]


def test_media_serves_only_customer_media_not_the_database_or_logs():
    from fastapi.testclient import TestClient
    from common import config
    from part_a.web import app as web
    (config.RUNS / "uploads").mkdir(parents=True, exist_ok=True)
    (config.RUNS / "uploads" / "photo.png").write_bytes(b"x")
    (config.RUNS / "logs").mkdir(parents=True, exist_ok=True)
    (config.RUNS / "logs" / "run.jsonl").write_text("{}")
    client = TestClient(web.app)
    assert client.get("/media/images/S4_controller_alarm.png").status_code == 200
    assert client.get("/media/uploads/photo.png").status_code == 200
    for path in ("test.sqlite", "logs/run.jsonl", "../.env", "..%2F..%2F.env"):
        assert client.get(f"/media/{path}").status_code == 404, path
