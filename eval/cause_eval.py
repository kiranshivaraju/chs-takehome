"""Part B: can Jev or an LLM judge 'shared cause?' and 'which cause?' from the facts our code produces?

    CHS_LLM_MODE=live .venv/bin/python eval/cause_eval.py

Same facts, same two questions, same fixed list of causes for both. Results: eval/results/cause_<timestamp>.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import config, llm  # noqa: E402
from common.llm import AIError  # noqa: E402

CASES = json.loads((ROOT / "eval" / "cause_cases.json").read_text())["cases"]
CAUSES = {
    "gateway or data pipeline fault": "the device or software that collects and forwards readings is failing: frozen, missing or garbled readings from a group of meters",
    "central chiller plant problem": "the building's central plant is supplying chilled water that is too warm",
    "software or decoding error": "readings are processed or decoded wrongly by software: impossible jumps, negative totals, identical offsets",
    "meter replaced or reset": "a meter was swapped or its memory reset, so its totals restarted from zero",
    "meter not commissioned or wrongly configured": "the meter was set up wrongly or never activated: wrong mode or settings, energy not calculated",
    "temperature sensor fault": "a temperature sensor is broken, unplugged or misplaced",
    "meter calculator fault": "the meter's energy calculation fails although its flow and temperature readings look fine",
    "valve stuck open": "a valve does not close, so water flows with little or no temperature rise",
    "separate unrelated faults": "the flagged meters have different problems that do not share one cause",
    "cannot tell from this data": "the data does not allow choosing between the likely causes",
}
SHARED_Q = {"type": "noul", "instructions": "A billing analyst reviews these flagged heat meters. Do the flagged meters most likely share one root cause?"}
CAUSE_Q = {"type": "choice", "instructions": "A billing analyst reviews these flagged chilled-water heat meters. What is the most likely cause?",
           "criteria": CAUSES}
LLM_SYSTEM = ("You are a billing analyst for chilled-water heat meters. Read the facts about flagged meters and answer two questions. "
              "1) shared: do the flagged meters most likely share one root cause? (true/false; null if only one meter). "
              "2) cause: the most likely cause, exactly one of these options:\n"
              + "\n".join(f"- {k}: {v}" for k, v in CAUSES.items())
              + "\nBe honest: choose 'cannot tell from this data' if the facts do not allow choosing. Return JSON only.")
LLM_SCHEMA = llm.schema(["shared", "cause"], shared={"type": ["boolean", "null"]}, cause={"enum": list(CAUSES)})


def multi(case):
    return case["kind"] != "single"


def run_jev(case):
    q = {"cause": CAUSE_Q, **({"shared": SHARED_Q} if multi(case) else {})}
    t0 = time.perf_counter()
    a = llm.jev(case["facts"], q, purpose="cause_eval")
    probs = a["cause"]["probabilities"]
    return {"cause": max(probs, key=probs.get), "cause_p": round(max(probs.values()), 2),
            "shared": (a["shared"]["noul"] >= 0.5) if multi(case) else None,
            "shared_p": round(a["shared"]["noul"], 2) if multi(case) else None, "ms": round((time.perf_counter() - t0) * 1000)}


def run_llm(case):
    t0 = time.perf_counter()
    out = llm.chat_json([{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": case["facts"]}],
                        model=config.CHAT_MODEL, purpose="cause_eval", max_tokens=500, schema=LLM_SCHEMA)
    return {"cause": out["cause"], "shared": out["shared"] if multi(case) else None, "ms": round((time.perf_counter() - t0) * 1000)}


def main():
    results = []
    for c in CASES:
        row = {"id": c["id"], "kind": c["kind"], "want_shared": c["shared"], "want_cause": c["cause"]}
        for name, fn in (("jev", run_jev), ("llm", run_llm)):
            try:
                row[name] = fn(c)
            except AIError as e:
                row[name] = {"error": str(e)[:120]}
        results.append(row)
        j, l = row["jev"], row["llm"]
        mark = lambda got, want: "ok" if got in want else "XX"  # noqa: E731
        print(f"{c['id']} {c['kind']:9} | Jev: {mark(j.get('cause'), c['cause'])} {j.get('cause', j.get('error'))!s:46} "
              f"(p {j.get('cause_p')}) shared={j.get('shared')}({j.get('shared_p')}) | "
              f"LLM: {mark(l.get('cause'), c['cause'])} {l.get('cause', l.get('error'))!s:46} shared={l.get('shared')}")
    for name in ("jev", "llm"):
        cause_ok = sum(r[name].get("cause") in r["want_cause"] for r in results)
        scored = [r for r in results if r["want_shared"] is not None]
        shared_ok = sum(r[name].get("shared") == r["want_shared"] for r in scored)
        ms = sorted(r[name].get("ms", 0) for r in results)
        print(f"\n{name.upper()}: cause {cause_ok}/{len(results)} | shared yes/no {shared_ok}/{len(scored)} | median {ms[len(ms)//2]} ms")
    out = ROOT / "eval" / "results" / f"cause_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
