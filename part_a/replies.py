"""What the assistant says. Code writes every message in English from fixed templates; the LLM only translates.

So the content (what we ask, what we promise, what we never say) is decided by code and is testable,
and the promise filter (guard.py) checks both the English and the translation before anything is sent.
If translation fails, the customer gets the English text; if all AI is down, a pre-written message.
"""
import re

from common import config, llm, runlog
from common.llm import AIError

from . import guard

ASK_TEXT = {
    "identity": "Could you tell me your name and the name of your company?",
    "site": "Which site or building is the equipment at? An area or address is fine.",
    "symptom": "What is happening with the equipment? Please describe the problem.",
    "machine": "Which machine is it? Please send the serial number, or a photo of the nameplate on the unit.",
    "impact": "How is this affecting your business right now?",
    "error_code": "If the unit's display shows an error code, please send it too.",
    "safety_check": "Just to check for your safety: is there any smoke, burning smell, sparks or gas smell right now?",
}

SAFETY_EN = ("For your safety: if it is safe to do so, switch the equipment off at the isolator, and keep people away from it. "
             "Please call our emergency line now: {line}. I have passed this to our team as an emergency (ticket {ticket}).")

# Pre-written fallbacks used when no AI is available at all (translations are ours; a native check is still pending).
CANNED = {
    "received": {
        "en": "Thank you for your message. We have received it and our team will get back to you.",
        "ar": "شكرًا لرسالتك. لقد استلمناها وسيتواصل معك فريقنا.",
        "hi": "आपके संदेश के लिए धन्यवाद। हमें यह मिल गया है और हमारी टीम आपसे संपर्क करेगी।",
        "ur": "آپ کے پیغام کا شکریہ۔ ہمیں یہ مل گیا ہے اور ہماری ٹیم آپ سے رابطہ کرے گی۔",
    },
    "resend": {
        "en": "Sorry, I could not understand your message. Could you type the problem, or send it again?",
        "ar": "عذرًا، لم أتمكن من فهم رسالتك. هل يمكنك كتابة المشكلة أو إرسالها مرة أخرى؟",
        "hi": "माफ़ कीजिए, मैं आपका संदेश समझ नहीं पाया। क्या आप समस्या लिखकर बता सकते हैं या दोबारा भेज सकते हैं?",
        "ur": "معذرت، میں آپ کا پیغام سمجھ نہیں سکا۔ کیا آپ مسئلہ لکھ کر بتا سکتے ہیں یا دوبارہ بھیج سکتے ہیں؟",
    },
    "received_safety": {  # sent when the AI is down: nothing can read the message, so the safety advice is conditional
        "en": "Thank you for your message. We have received it and our team will get back to you. If there is smoke, a burning smell, sparks or a gas smell: if it is safe to do so, switch the equipment off at the isolator, keep people away, and call our emergency line: {line}.",
        "ar": "شكرًا لرسالتك. لقد استلمناها وسيتواصل معك فريقنا. إذا كان هناك دخان أو رائحة احتراق أو شرر أو رائحة غاز: إذا كان ذلك آمنًا، أطفئ الجهاز من مفتاح العزل، وأبعد الأشخاص عنه، واتصل بخط الطوارئ: {line}.",
        "hi": "आपके संदेश के लिए धन्यवाद। हमें यह मिल गया है और हमारी टीम आपसे संपर्क करेगी। अगर धुआं, जलने की गंध, चिंगारी या गैस की गंध हो: अगर ऐसा करना सुरक्षित हो, तो उपकरण को आइसोलेटर से बंद कर दें, लोगों को दूर रखें, और हमारी इमरजेंसी लाइन पर कॉल करें: {line}।",
        "ur": "آپ کے پیغام کا شکریہ۔ ہمیں یہ مل گیا ہے اور ہماری ٹیم آپ سے رابطہ کرے گی۔ اگر دھواں، جلنے کی بو، چنگاری یا گیس کی بو ہو: اگر ایسا کرنا محفوظ ہو تو آلے کو آئسولیٹر سے بند کر دیں، لوگوں کو دور رکھیں، اور ہماری ایمرجنسی لائن پر کال کریں: {line}۔",
    },
}


def canned(kind: str, lang: str | None) -> tuple[str, str]:
    """(text, text_en). Unknown language: English plus Arabic, the two most likely in Dubai."""
    texts = {k: v.format(line=config.EMERGENCY_LINE) for k, v in CANNED[kind].items()}
    text = texts.get(lang) or (texts["en"] + "\n\n" + texts["ar"])
    return text, texts["en"]


def _machine_option(m: dict) -> str:
    return f"the {m['type']} ({m['location_in_site']})"


def build_english(kind: str, case, *, greet: bool, ask: list[str] = (), machine_options: list[dict] = (),
                  desk_open: bool = True, unclear_parts: list[str] = ()) -> str:
    """Every assistant message, in English, from fixed parts. No free text from the customer or the LLM."""
    parts = []
    if greet:
        parts.append(f"Hello {case.contact_name}, thank you for your message." if case.verified and case.contact_name
                     else "Hello, thank you for your message.")
    if unclear_parts:
        parts.append(f"Sorry, I could not make out your {' or '.join(unclear_parts)}, but I have the rest.")

    if kind == "ask":
        for item in ask:
            if item == "machine_choice":
                opts = " or ".join(_machine_option(m) for m in machine_options)
                parts.append(f"Which unit is it: {opts}?")
            elif item == "machine_confirm":
                parts.append(f"Is it {_machine_option(machine_options[0])}?")
            else:
                parts.append(ASK_TEXT[item])
    elif kind == "safety":
        return " ".join(parts + [SAFETY_EN.format(line=config.EMERGENCY_LINE, ticket=case.ticket_id)])
    elif kind == "safety_check":
        parts.append(ASK_TEXT["safety_check"])
    elif kind == "resend":
        parts.append("Sorry, I could not understand your message. Could you type the problem, or send the voice note or photo again?")
    elif kind == "handoff_unclear":
        parts.append(f"Sorry, I still could not understand. I have passed your message to our team (ticket {case.ticket_id}) "
                     "and someone will contact you.")
    elif kind in ("logged", "escalated", "updated"):
        if kind == "escalated":
            parts.append(f"I have flagged this as urgent and passed it to our team (ticket {case.ticket_id}). "
                         "A dispatcher will contact you as soon as possible.")
        elif kind == "updated":
            parts.append(f"Thank you, I have added this to your ticket {case.ticket_id}.")
        else:
            parts.append(f"I have logged your request as ticket {case.ticket_id} and passed it to our service team. "
                         "A dispatcher will contact you to agree the visit.")
        if case.requested_time:
            parts.append("I have passed your timing request to the dispatcher. It is a request for now, not a confirmed booking.")
        if case.duplicate_of:
            parts.append(f"This may be related to your open request {case.duplicate_of}; the dispatcher will check it.")
        if not case.verified:
            parts.append("As I could not match this number to our records, a member of our team will call you back "
                         "to confirm your details before anything is booked.")
        if ask:  # any remaining questions ride along
            parts.extend(ASK_TEXT.get(i, "") for i in ask if i in ASK_TEXT)
    if not desk_open and kind not in ("safety",):
        if kind == "escalated":
            parts.append(f"Our service desk is closed right now. For this emergency, please call our emergency line: {config.EMERGENCY_LINE}.")
        else:
            parts.append("Our service desk is closed right now; the team will reply when it opens on the next working day.")
    return " ".join(p for p in parts if p)


TEXT_SCHEMA = llm.schema(["text"], text={"type": "string", "minLength": 1})
TRANSLATE_SYSTEM = ("Translate this WhatsApp message from a customer-service desk into the language with ISO code '{lang}'. "
                    "Polite, natural WhatsApp style. Translate machine and location descriptions too. "
                    "Keep people's names, serial numbers and placeholders like [[IDA]] exactly as written. "
                    "Do not add, remove or soften anything, and do not add any time, date or price. "
                    'Return JSON only: {{"text": "..."}}')


_IDS = re.compile(r"TCK-\d+|\+\d[\d ]{6,}\d")  # ticket numbers and phone numbers


def translate(text_en: str, lang: str | None) -> str:
    """Translated text that passed the checks, or the English text if translation is not possible.

    Ticket and phone numbers are swapped for placeholders first, so the translator cannot alter them and the same
    sentence for a different ticket is the same request (replays do not depend on ticket numbering)."""
    if not lang or lang == "en":
        return text_en
    ids = list(dict.fromkeys(_IDS.findall(text_en)))
    masked = text_en
    for i, value in enumerate(ids):
        masked = masked.replace(value, f"[[ID{chr(65 + i)}]]")
    text = _translate_masked(masked, lang)
    if text is None or any(text.count(f"[[ID{chr(65 + i)}]]") != masked.count(f"[[ID{chr(65 + i)}]]") for i in range(len(ids))):
        runlog.event("translation_fallback_english", lang=lang)
        return text_en
    for i, value in enumerate(ids):
        text = text.replace(f"[[ID{chr(65 + i)}]]", value)
    return text


def _translate_masked(text_en: str, lang: str) -> str | None:
    problem = ""
    for attempt in range(2):
        system = TRANSLATE_SYSTEM.format(lang=lang)
        if "\n" in text_en:  # only multi-line messages get this, so recorded single-line replays stay valid
            system += " Keep the same line breaks. Translate day and month names too."
        if problem:  # a different request on retry, otherwise record/replay and temperature 0 give the same answer
            system += f" Your previous translation was rejected ({problem}); translate again carefully."
        try:
            out = llm.chat_json([{"role": "system", "content": system},
                                 {"role": "user", "content": text_en}],
                                model=config.CHAT_MODEL, purpose="translate", max_tokens=900, schema=TEXT_SCHEMA)
            text = str(out["text"]).strip()
            extra, stray = guard.extra_digits(text, text_en), guard.stray_latin_words(text, text_en)
            if text and not extra and not stray:
                return text
            problem = f"it added numbers {sorted(extra)}" if extra else f"it contained stray English fragments {stray}"
            runlog.event("translation_rejected", attempt=attempt, extra_digits=dict(extra), stray_latin=stray, text=text)
        except AIError as e:
            runlog.event("translation_failed", attempt=attempt, error=str(e))
    return None


def render(kind: str, case, lang: str | None, **kw) -> tuple[str, str]:
    """(text to send, English version). Falls back to a canned message if the English draft ever trips the filter."""
    text_en = build_english(kind, case, **kw)
    problems = guard.promise_violations(text_en)
    if problems:  # should never happen with fixed templates; if it does, send the safest message we have
        runlog.event("template_blocked", kind=kind, problems=problems, text_en=text_en)
        return canned("received", lang)
    return translate(text_en, lang), text_en
