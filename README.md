# CHS take-home (AIL-2611)

Part A: a WhatsApp service-ticket assistant with a human dispatcher. Part B: morning triage of billing flags, with a
human review of every draft work order.
All data is the synthetic pack in `sample_data/`.

## Run it (Python 3.11, ffmpeg for live voice notes)

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                                   # add keys, or set CHS_LLM_MODE=replay to run with none
.venv/bin/python -m part_a.run_scenarios && .venv/bin/python -m part_b.triage    # A: 7 scenarios; B: morning summary
.venv/bin/uvicorn part_a.web.app:app --port 8000 & .venv/bin/uvicorn part_b.web.app:app --port 8001
.venv/bin/python -m pytest -q                          # Part A + Part B tests, offline, no keys needed
```

Part A: chat at localhost:8000, dispatcher board at localhost:8000/dispatcher. Part B: review page at localhost:8001.
Part B on another night's files (same columns): `.venv/bin/python -m part_b.triage --data path/to/folder`, or start the
review page with `CHS_PARTB_DATA=path/to/folder` so its "Run triage" button uses that folder. Nothing is tied to the
sample: dates, building, gateway and meter names, the tariff and its constants are all read from the folder
(`part_b/tests/test_other_night.py` runs a renamed, date-shifted night with another tariff). A flagged meter missing
from meters.csv or without readings is listed under "Problems in tonight's files" and gets no money, rather than
stopping the run; a rule code the tool does not know is described from the flag's own message at low confidence.
In replay mode an unseen night has no recorded AI replies, so every work order comes from the code-written template.

> **Which keys you need.** For **your own scenarios** (anything not in `scenarios_visible.json`) run live with keys:
> without them every model call fails, so every new scenario gets the pre-written "we received your message" reply
> and goes to a person (the designed outage behaviour, not the assistant). `OPENROUTER_API_KEY` alone is enough:
> urgency then comes from the Gemini second opinion on every message instead of Jev, which works but is slower and
> costs a little more. `TYPESAFE_API_KEY` adds Jev.
>
> **No keys at all:** `CHS_LLM_MODE=replay` answers model calls from `replays/` (recorded on a live run), so the 7
> visible scenarios and the tests run exactly as recorded.

Environment (`.env.example`): `OPENROUTER_API_KEY` (chat, vision, audio), `TYPESAFE_API_KEY` (Jev, urgency),
`CHS_LLM_MODE` = `live` | `record` | `replay`, `CHS_DISPATCHER_KEY` (the board asks for it; default `demo-dispatcher`). Optional: `CHS_NOW` pins the clock (the scenario runner pins a Thursday
10:30 Dubai so runs repeat), `CHS_QUIET_SECONDS` (default 10).

**Follow one scenario step by step:** `.venv/bin/python -m part_a.run_scenarios --only S3`, then
`.venv/bin/python -m part_a.show_run S3` prints each step: messages in, transcript, photo reading, extracted facts,
what Jev read and decided, the ticket, and the reply (`--raw` for the full log). `show_run +9715...` does the same for
a conversation typed in the web page.

**Watch it in the browser without keys:** `CHS_NOW=2026-12-03T10:30:00+04:00 CHS_LLM_MODE=replay .venv/bin/uvicorn part_a.web.app:app --port 8000`,
pick a scenario contact and press "Send scenario messages". The pinned clock makes the requests match the recording;
follow-ups must be typed as in `part_a/scenario_followups.json`. With keys (`CHS_LLM_MODE=live`) you can type anything.

Other scenario files in the same format: `.venv/bin/python -m part_a.run_scenarios path/to/scenarios.json`.

## Part A: how it works

```
WhatsApp page ──► SQLite queue ──► worker (waits for 10 s of quiet, groups a burst of messages)
                                      │
   understand (LLM)   voice -> gpt-audio-mini transcript; photo -> Gemini reads serial / alarm; text -> facts JSON
   look up (code)     phone -> customer (or unverified); serial -> machine, only within the sender's own sites; open tickets
   judge (Jev)        urgency P1-P4 + "hazard right now?"; Gemini second opinion below 0.75 confidence
   decide (code)      what is missing, what to ask (max 2 per message, never the same twice, max 3 rounds), status
   reply              English template -> LLM translation -> promise filter -> outbox
                                      │
                    ticket (ticket_schema.json) ──► dispatcher Kanban board ──► Approve ──► visit confirmation
```

**The AI understands and translates; code makes every risky decision.**

| Risk | Where it is handled |
|---|---|
| Promising a time, price or cover | Replies are fixed English templates (`replies.py`); the LLM only translates. `guard.py` blocks time/price/cover words in the English and any digit the translation adds (Arabic, Urdu, Devanagari digits normalised). `outbox.send_assistant` refuses anything that fails. |
| Bot confirming a visit | `outbox.send_confirmation` only sends for a ticket a named dispatcher approved; the message must match the visit entered. Customer's "3pm today" goes to `customer_requested_time`, verbatim. |
| Unknown number | `customer_verified=false`, no customer, site or contract on the ticket, no record shown or offered; a serial they give is a private hint for the dispatcher. Approve stays locked until the dispatcher records the call-back. |
| Prompt injection | Customer text only reaches the fact-extraction call, as delimited data; replies are templates, so instructions in a message cannot change what the bot says. |
| Safety | Jev's "hazard right now?" (tested: 15/15 on "no smoke" style negations, where a keyword rule got 6/15). Hazard: safety message, emergency line, P1, `escalated_to_human_now`. Unsure: one check question. |
| AI down or rubbish | Retries with backoff, a second model, a JSON repair retry, a translation check; if all fail, a pre-written reply (EN/AR/HI/UR) that also says what to do if there is smoke, burning, sparks or gas (no guessing from words: nothing can read the message), and the ticket goes to the top of the board, "not assessed", for a person to read now. Try it: "simulate AI outage" on the chat page. |
| Duplicate tickets | Same machine as an open ticket: `duplicate_of` set and flagged on the board; the dispatcher decides. |

**Dispatcher board** (`/dispatcher`): columns Waiting on customer / To check / In review / Approved / Closed, rows P1 to P4
(P1 always on top). A card shows unverified, duplicate, needs-more-info, customer-replied and language badges. Approve
shows the message in the customer's language plus a back-translation before sending. Every action is in an audit trail.

**Logs:** every batch writes `runs/logs/<YYYYMMDD>/<time>_conv_<phone>.jsonl`: messages in, each model call (provider,
purpose, latency, tokens, replayed or not), extracted facts, urgency decision, ticket, message sent.

**Model choices were measured, not assumed** (`scripts/model_bakeoff.py`, `eval/`): gpt-audio-mini was the only audio
model right on both runs of the real voice notes; Jev scored 50/50 on hand-labelled urgency cases with the policy prompt the app uses in 9 languages
(Laya, the open-source alternative, at best 44%). Raw results: `eval/results/`.

### What is mocked, and known limits

- WhatsApp is a web page; the queue and database are SQLite. The board's API needs a shared dispatcher key, a stand-in
  for staff login; the dispatcher's name is typed in, not taken from a login. The chat page is a customer simulator and
  can open any number's chat.
- Run one worker only (the web app starts it). Two worker processes on one database could pick up the same batch.
- Once a machine is confirmed or read from a photo, a later different serial does not replace it; the dispatcher fixes it.
- Rescheduling an approved visit is not supported yet; a customer's "can you make it 4pm?" is flagged on the booked ticket.
- Follow-up answers for the visible scenarios are scripted (`part_a/scenario_followups.json`); unseen scenarios run without.
- The pre-written outage replies (AR/HI/UR) are my translations and need a native speaker's check.
- Urgency tests use 50 cases I wrote; real WhatsApp messages will be messier.
- Translation keeps the meaning but is not reviewed per message; numbers and stray fragments are checked, wording is not.
- Dispatcher "Close" covers duplicate/resolved; there is no edit-ticket or message-the-customer action yet.

## Part B: morning triage

The design note for the two next features (AI estimates, monthly efficiency report) is in `PART_B_DESIGN_NOTE.pdf`; the one-page write-up (trade-offs, next 2 weeks, monthly cost, AI-use declaration) is in `WRITEUP.pdf`.

```
one night's files ──► data.py    one record per flagged meter; nightly use = today's total − yesterday's
                 ──► grouping.py six checks run on ALL meters (catch-up, identical drop, never commissioned,
                                 building-wide, install batch, same gateway); each meter goes to the highest-priority
                                 match, the other matches are kept as "also seen as"; every member is checked against
                                 its group's story and taken out if it does not fit (faults.py: what each fault
                                 looks like in the readings, when it started, which extra rules it explains)
                 ──► money.py    AED at risk per meter, by a per-rule method table, summed per group
                 ──► causes.py   cause, confidence, owner, urgency from a fixed table built on the brief's primer; a
                                 second problem for a different team becomes its own item
                 ──► patterns.py links across items (same fixed value, floor clusters) added as evidence
                 ──► writer.py   ONE LLM call per item: cause judgement (from a fixed list), possible link to a nearby
                                 item, draft work order; code fact-checks the text
                 ──► runs/partB/<night>/triage.json + morning_summary.md (hold before billing, held bills safe to
                                 release after a check, urgent with no bill effect, patterns, ranked items)
                                 ──► review page (port 8001): approve / edit /
                                 reject each draft; decisions and history in review.json; "Export approved" writes
                                 work_orders_approved.json. Nothing is sent.
```

**Code does every number and every decision; the LLM only judges and writes, and cannot change them.**

| Question the brief asks | Answer |
|---|---|
| Who does the arithmetic? | Code (`money.py`). Each real problem on a meter is priced separately and the costliest one is the meter's money (the others are noted, not added: same night's bill). Real use is estimated with the first usable method for that problem's rule: physics (1.163 × water × measured rise), water × kWh/m³ from the tariff file, own history (average of up to 7 good nights before the fault; stale or implausible history falls back), or typical use. AED/night = (estimate − recorded) × tariff; within ±20% = unaffected. |
| How is a meter, number or cause kept out if it is not in the data? | Causes come from a fixed table tied to the check that formed each group. The LLM picks its suggestion from a fixed list (structured output), and every meter, gateway, number and AED amount in its text must appear in the facts it was given; otherwise the reviewer gets a code-written template and sees the rejected text. Owner and urgency in the work order are always code's. |
| Flags that do not affect the bill | Ranked last and said so: F2 (CHS Low), catch-up readings after missed nights (bill correct), spikes whose energy matches 1.163 × water × rise (the meter measured what flowed), and a building-wide warm supply (meter right; less revenue, not a billing error). Urgent ones (Block D's plant) are also listed at the top. |
| Is "too low" all lost money? | No, and the summary splits it: lost unless checked (Medium, billed as recorded), held or estimated (High: cash delayed), delayed (frozen readings catch up), and residents over-billed (refund risk). |
| Honest "cannot tell" | E.g. water flowing with no temperature rise (empty flat with a stuck valve, or sensors hiding real use); Block B's batch (settings change or site visit); Block D (whole plant or one branch, since only 20 of 120 meters are flagged). |

On the sample night: 113 flags → 93 meters → **49 items** (6 groups, 43 single meters). Biggest items: four new Block C
meters that have never recorded energy since installation (about AED 370 a night; one is a 650 kWh/night retail unit),
a retail unit recording a tenth of its water's energy (about AED 170 a night), a meter over-billing a resident by
about AED 150 a night, and a frozen gateway in Block E (12 meters, about AED 200 a night delayed, not lost). Three
bills to hold before the billing run: running totals that went down would give residents a credit.

How the design was tested before building it (`eval/`): grouping thresholds tried at 1 to 5 nights
(`grouping_compare.py`), the money table run on every meter twice (`money_check.py`, which found that "own history" was
already faulty for some meters), and Jev vs the LLM on 17 labelled cause cases (`cause_eval.py`: LLM 15/17, Jev 13/17,
Jev weaker at spotting unrelated faults). `estimate_backtest.py` hides healthy nights and estimates them from the
meter's own history, to check the error range quoted in the design note.

### Part B known limits

- One night of sample data; the thresholds (2 nights, 7 days, 10% and half the floors) are tuned on it. New patterns
  that no check covers become single meters.
- Only flagged meters have readings, so we cannot see how many meters sit behind a gateway or whether the other 100
  Block D meters are affected.
- Money for faults older than our 14 nights assumes the earlier nights were similar ("at least N nights").
- The review page has no login (the brief puts authentication out of scope); it never sends anything.
- The fact-check covers meters, gateways, units and numbers. A cause described in the work order's own words is not
  checked against the data: the official cause comes from the rule table, and the AI's cause pick is limited to a fixed
  list, but its free-text sentences are only reviewed by the person approving them.
