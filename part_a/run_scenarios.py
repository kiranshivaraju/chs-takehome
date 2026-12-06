"""Run scenario conversations end to end and save transcript + final ticket for each.

    python -m part_a.run_scenarios                      # the 7 visible scenarios
    python -m part_a.run_scenarios path/to/other.json   # any file in the same format (unseen scenarios)
    python -m part_a.run_scenarios --only S3 S4

Messages go through the same queue and agent as the web page, without the 10 s wait. The clock is pinned
(CHS_NOW, default a Thursday 10:30 in Dubai) so runs and replays are repeatable. Results: runs/scenarios/.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("CHS_NOW", "2026-12-03T10:30:00+04:00")

from common import config  # noqa: E402

from . import agent, store  # noqa: E402

FOLLOWUPS = config.ROOT / "part_a" / "scenario_followups.json"
KEEP_GOING = {"ask", "resend", "safety_check"}  # the assistant asked the customer something


def _to_inbox(sid: str, turn: int, phone: str, messages: list[dict]) -> list[dict]:
    rows = []
    for i, m in enumerate(messages):
        kind = m["type"]
        text = m.get("content") if kind == "text" else None
        file = m.get("file") if kind != "text" else None
        store.enqueue(f"{sid}-{turn}-{i}", phone, kind, text, file, state="done")  # processed directly below
        rows.append({"msg_id": f"{sid}-{turn}-{i}", "kind": kind, "text": text, "file": file})
    return rows


def run(scenario: dict, followups: list) -> dict:
    sid, phone = scenario["id"], scenario["from_phone"]
    store.drop_case(phone)
    turns, outcome = [], agent.process_batch(phone, _to_inbox(sid, 0, phone, scenario["messages"]))
    turns.append({"customer": scenario["messages"], "assistant": outcome})
    for n, reply in enumerate(followups, start=1):
        if outcome.get("reply_kind") not in KEEP_GOING:
            break
        outcome = agent.process_batch(phone, _to_inbox(sid, n, phone, reply))
        turns.append({"customer": reply, "assistant": outcome})
    t = store.get_ticket(outcome["ticket_id"]) if outcome.get("ticket_id") else None
    return {"id": sid, "title": scenario.get("title"), "phone": phone, "turns": turns,
            "ticket": t["ticket"] if t else None, "board": t["board"] if t else None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=str(config.DATA_A / "scenarios_visible.json"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--keep-db", action="store_true", help="do not clear the board first")
    args = ap.parse_args(argv)

    store.connect()
    if not args.keep_db:
        store.reset()
    scenarios = json.loads(open(args.file).read())["scenarios"]
    followups = json.loads(FOLLOWUPS.read_text()) if FOLLOWUPS.exists() else {}
    out_dir = config.RUNS / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"LLM mode: {config.LLM_MODE} | clock: {config.now():%a %Y-%m-%d %H:%M} Dubai\n")
    for sc in scenarios:
        if args.only and sc["id"] not in args.only:
            continue
        res = run(sc, followups.get(sc["id"], []))
        (out_dir / f"{sc['id']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
        t = res["ticket"] or {}
        print(f"=== {sc['id']}: {sc.get('title', '')}")
        for i, turn in enumerate(res["turns"]):
            a = turn["assistant"]
            print(f"  turn {i}: [{a.get('reply_kind')}] {a.get('reply_en')}")
            if a.get("reply") != a.get("reply_en"):
                print(f"          ({a.get('reply')})")
        print(f"  ticket {a.get('ticket_id')}: status={t.get('status')} board={res['board']} urgency={t.get('urgency_suggested')} "
              f"verified={t.get('customer_verified')} machine={t.get('machine_serial')} ({t.get('machine_match')}) "
              f"lang={t.get('customer_language')} requested={t.get('customer_requested_time')!r} dup={t.get('duplicate_of')} "
              f"missing={t.get('missing_info')}\n")
    print(f"Saved transcripts and tickets in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
