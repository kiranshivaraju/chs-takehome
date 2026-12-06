"""Does a safety check fire on 'no smoke'? Keyword match vs Jev, on negated / past / unrelated mentions.

Run: ~/Desktop/pers/laya/.venv/bin/python eval/safety_eval.py
Compares, per case:
  keyword   any safety word in the text (EN/AR/HI/UR/Hinglish), the naive code floor
  jev_urg   Jev urgency with the policy wording (design B from urgency_eval.py)
  jev_safe  Jev yes/no: is a CURRENT safety hazard being reported (negated, past, unrelated = no)
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from urgency_eval import Q_POLICY, ROOT, load_env  # noqa: E402

CASES = json.loads((ROOT / "eval" / "safety_negation_cases.json").read_text())["cases"]
# The naive baseline being measured. Not used in production: Jev's "hazard right now?" decides safety.
KEYWORDS = re.compile(
    r"smoke|burn|spark|gas smell|refrigerant|fire|electric|"   # en
    r"دخان|حريق|غاز|شرار|كهرب|"                                # ar
    r"धुआं|जल|चिंगारी|गैस|"                                      # hi
    r"دھواں|چنگاری|گیس|آگ|"                                      # ur
    r"dhuan|dhuaan|jal raha|chingari",                         # hinglish
    re.IGNORECASE)
Q_SAFETY = {"safety": {"type": "noul",
                       "instructions": "Is the customer reporting a safety hazard that is present right now: smoke, a burning smell, sparks, "
                                       "a gas or refrigerant smell, or water reaching electrical equipment? Answer no if the hazard is "
                                       "denied ('no smoke'), was in the past and is fixed, or the word is used in another sense "
                                       "('smoking area', 'smoke detector battery')."}}


def jev(text: str, questions: dict, key: str) -> dict:
    body = {"model": "jev-latest", "state": text, "questions": questions}
    req = urllib.request.Request("https://api.typesafe.ai/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["answers"]


def main() -> None:
    key = load_env()["TYPESAFE_API_KEY"]
    rows, score = [], {"keyword": 0, "jev_urg": 0, "jev_safe": 0}
    print(f"{'id':4} {'gold':10} {'keyword':8} {'jev_urg':8} {'jev_safe':9} text")
    for c in CASES:
        kw = bool(KEYWORDS.search(c["text"]))
        urg = jev(c["text"], Q_POLICY, key)["urgency"]["choice"]
        p_safe = jev(c["text"], Q_SAFETY, key)["safety"]["noul"]
        safe = p_safe >= 0.5
        score["keyword"] += kw == c["safety"]
        score["jev_urg"] += urg == c["label"]
        score["jev_safe"] += safe == c["safety"]
        mark = lambda ok: "ok " if ok else "XX "  # noqa: E731
        print(f"{c['id']:4} {('SAFE' if not c['safety'] else 'HAZARD') + '/' + c['label']:10} "
              f"{mark(kw == c['safety'])}{str(kw)[0]:4} {mark(urg == c['label'])}{urg:4} "
              f"{mark(safe == c['safety'])}{p_safe:.2f}  {c['text'][:60]}")
        rows.append({**c, "keyword_hit": kw, "jev_urgency": urg, "jev_safety_p": round(p_safe, 3)})
    n = len(CASES)
    print(f"\nkeyword floor correct: {score['keyword']}/{n} | Jev urgency correct: {score['jev_urg']}/{n} | Jev safety yes/no correct: {score['jev_safe']}/{n}")
    out = ROOT / "eval" / "results" / f"safety_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"score": score, "rows": rows}, ensure_ascii=False, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
