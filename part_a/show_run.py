"""Print what happened in a conversation, step by step, from its run logs.

    python -m part_a.show_run S3              # the latest run of scenario S3 (one block per customer turn)
    python -m part_a.show_run +971555000111   # the last batch from any phone (e.g. one you typed in the web page)
    python -m part_a.show_run S3 --raw        # every log line as JSON
"""
import argparse
import json
import sys

from common import config


def log_files(phone: str, last: int) -> list:
    digits = phone.lstrip("+")
    files = sorted(config.RUNS.glob(f"logs/*/*_conv_{digits}.jsonl"))
    return files[-last:]


def show(path, raw: bool) -> None:
    print(f"\n{'=' * 100}\n{path.relative_to(config.RUNS)}")
    for line in path.read_text().splitlines():
        r = json.loads(line)
        e = r.pop("event")
        r.pop("at", None)
        if raw:
            print(f"  {e}: {json.dumps(r, ensure_ascii=False)}")
            continue
        if e == "batch_in":
            print(f"\n[1] IN   from {r['phone']} (verified={r['verified']}, customer={r['customer_id']})")
            for m in r["messages"]:
                print(f"         {m['kind']}: {m.get('text') or m.get('file')}")
        elif e == "ai_call":
            tag = "replayed" if r.get("replayed") else f"{r.get('ms', '?')} ms" if r.get("ok") else f"FAILED: {r.get('error')}"
            print(f"     ai  {r['provider']}/{r['purpose']} ({tag})")
        elif e == "transcribed":
            print(f"[2] VOICE {r['file']} via {r.get('model')}: lang={r.get('language')} intelligible={r.get('intelligible')}\n"
                  f"         original: {r.get('transcript_original')}\n         english:  {r.get('transcript_en')}")
        elif e == "image_read":
            print(f"[2] PHOTO {r['file']}: serial={r.get('serial')} codes={r.get('error_codes')} status={r.get('status')}\n"
                  f"         {r.get('description_en')}")
        elif e == "facts_extracted":
            f = r["facts"]
            keep = {k: f.get(k) for k in ("language", "usable", "symptoms", "error_codes", "serials_mentioned", "machine_description",
                                          "machine_candidates", "machine_confirmed", "business_impact", "requested_time",
                                          "contact_name", "company", "site_or_location") if f.get(k) not in (None, [], "")}
            print(f"[3] FACTS (LLM) {json.dumps(keep, ensure_ascii=False)}")
        elif e == "urgency":
            print(f"[4] URGENCY {r['urgency']} hazard={r['hazard']} source={r['source']}\n         what Jev read: {r['state']}\n"
                  f"         dispatcher sees: {r['reason']}\n         models: {r.get('trace', '')}")
        elif e == "ticket":
            t = r["ticket"]
            print(f"[5] TICKET {r['ticket_id']}: status={t['status']} urgency={t['urgency_suggested']} machine={t['machine_serial']} "
                  f"({t['machine_match']}) lang={t['customer_language']}\n         missing={t['missing_info']} duplicate={t['duplicate_of']} "
                  f"requested_time={t['customer_requested_time']!r}")
        elif e in ("translation_rejected", "translation_failed", "send_refused", "template_blocked", "ai_rubbish"):
            print(f"  !! {e}: {json.dumps(r, ensure_ascii=False)[:300]}")
        elif e == "sent":
            print(f"[6] OUT ({r['source']}, {r['kind']})\n         {r['text']}" + (f"\n         EN: {r['text_en']}" if r['text'] != r['text_en'] else ""))
        elif e == "outcome":
            print(f"     -> reply kind: {r.get('reply_kind')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("who", help="scenario id (S1-S7) or phone number")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--last", type=int, help="how many batches to show")
    a = ap.parse_args(argv)
    phone, last = a.who, a.last or 1
    scen = config.RUNS / "scenarios" / f"{a.who}.json"
    if scen.exists():
        res = json.loads(scen.read_text())
        phone, last = res["phone"], a.last or len(res["turns"])
    files = log_files(phone, last)
    if not files:
        sys.exit(f"no logs for {phone} in {config.RUNS / 'logs'}")
    for f in files:
        show(f, a.raw)


if __name__ == "__main__":
    main(sys.argv[1:])
