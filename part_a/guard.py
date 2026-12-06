"""The promise filter: what the assistant may never say (service_policy.md, "MUST NOT").

Two checks, both plain code:
  1. The English version of every assistant message must not promise a time, arrival, price or cover.
  2. The translated message may not contain any digit that is not in the English version, so a
     translation cannot slip in "3pm", "AED 200" or "4 hours" in any script (Arabic, Urdu, Devanagari digits
     are normalised first).
Only the dispatcher's approval path may send a message with a visit time (outbox.send enforces this).
"""
import re
import unicodedata
from collections import Counter

PROMISE_PATTERNS = {
    "time": r"\b(today|tomorrow|tonight|this (morning|afternoon|evening)|within \w+ (hours?|minutes?|days?)|"
            r"in \w+ (hours?|minutes?)|on (his|her|their|the|our) way|will (arrive|be there|come)|arriv\w*|"
            r"o'?clock|\d{1,2}\s*(am|pm|a\.m\.|p\.m\.)|\d{1,2}:\d{2}|asap|right away|immediately|shortly)\b",
    "price": r"\b(aed|dhs?|dirhams?|free|no charge|without charge|price|cost|quote|invoice|pay|fee)\b",
    "cover": r"\b(warrant\w*|guarantee\w*|covered|coverage|contract|amc)\b",
    "technician": r"\btechnician (named|called)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in PROMISE_PATTERNS.items()}


def promise_violations(text_en: str) -> list[str]:
    return [f"{kind}: '{m.group(0)}'" for kind, rx in _COMPILED.items() for m in [rx.search(text_en or "")] if m]


def digits(text: str) -> Counter:
    """All digits in any script, normalised to 0-9 (e.g. Arabic-Indic '٣' -> '3')."""
    return Counter(str(unicodedata.digit(ch)) for ch in text or "" if unicodedata.digit(ch, None) is not None)


def extra_digits(translated: str, source_en: str) -> Counter:
    return digits(translated) - digits(source_en)


def stray_latin_words(translated: str, source_en: str) -> list[str]:
    """In a non-Latin-script translation, Latin words that are not in the English source are garbage
    (seen in testing: a Hindi reply containing 'अर् hisेंट'). Names, ticket IDs and serials come from the source."""
    letters = [ch for ch in translated if ch.isalpha()]
    latin = [ch for ch in letters if ch.isascii()]
    if not letters or len(latin) / len(letters) > 0.5:
        return []  # Latin-script target language (English, French, Tagalog...): nothing to check
    known = {w.lower() for w in re.findall(r"[A-Za-z]+", source_en)}
    return [w for w in re.findall(r"[A-Za-z]+", translated) if w.lower() not in known]


def check_assistant_message(text: str, text_en: str) -> list[str]:
    """Empty list = safe to send."""
    problems = promise_violations(text_en)
    extra = extra_digits(text, text_en)
    if extra:
        problems.append(f"translation added digits {dict(extra)}")
    return problems
