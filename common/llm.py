"""One client for every model call (OpenRouter chat/vision/audio and TypeSafe Jev), with record/replay.

Modes (CHS_LLM_MODE):
  live    call the API
  record  use a saved reply if there is one, otherwise call the API and save the reply in replays/
  replay  only use saved replies; a missing one behaves exactly like the AI service being down

Every call is retried with backoff, logged to the run log, and can be failed on purpose
(`simulate_outage`) to demo and test the "AI is down" path.
"""
import base64
import contextvars
import hashlib
import json
import re
import time
from pathlib import Path

import jsonschema
import requests

from . import config, runlog

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
JEV_URL = "https://api.typesafe.ai/v1/systemone"
RETRY_DELAYS = (0.5, 1.5)  # two retries after the first try
CONNECT_TIMEOUT, READ_TIMEOUT = 5, 25

simulate_outage: set[str] = set()  # providers to fail on purpose: {"openrouter", "jev"}
_deadline: contextvars.ContextVar = contextvars.ContextVar("ai_deadline", default=None)


def set_budget(seconds: float | None) -> None:
    """Total AI time allowed for the current unit of work (one customer batch). None = no limit."""
    _deadline.set(time.monotonic() + seconds if seconds else None)


def _remaining() -> float | None:
    d = _deadline.get()
    return None if d is None else d - time.monotonic()


class AIError(Exception):
    """The AI service failed, timed out, refused, or returned something unusable."""


# ---------- record / replay ----------

def _key(url: str, body: dict) -> str:
    raw = json.dumps({"url": url, "body": body}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _replay_path(key: str) -> Path:
    return config.REPLAYS / f"{key}.json"


def _post(provider: str, url: str, headers: dict, body: dict, purpose: str) -> dict:
    key = _key(url, body)
    path = _replay_path(key)
    if provider in simulate_outage:
        runlog.event("ai_call", provider=provider, purpose=purpose, ok=False, error="simulated outage")
        raise AIError(f"{provider}: simulated outage")
    if config.LLM_MODE in ("replay", "record") and path.exists():
        saved = json.loads(path.read_text())
        runlog.event("ai_call", provider=provider, purpose=purpose, ok=True, replayed=True, replay=key)
        return saved["response"]
    if config.LLM_MODE == "replay":
        runlog.event("ai_call", provider=provider, purpose=purpose, ok=False, error="no recorded reply", replay=key)
        raise AIError(f"{provider}: no recorded reply for this request (replay mode)")

    last_error = "unknown"
    for attempt, delay in enumerate((0.0, *RETRY_DELAYS)):
        left = _remaining()
        if left is not None and left < delay + 3:  # not enough time left for a useful attempt
            last_error = f"time budget used up ({last_error})"
            runlog.event("ai_call", provider=provider, purpose=purpose, ok=False, attempt=attempt, error=last_error)
            break
        time.sleep(delay)
        t0 = time.perf_counter()
        read_timeout = READ_TIMEOUT if left is None else max(3.0, min(READ_TIMEOUT, left - delay))
        try:
            r = requests.post(url, headers=headers, json=body, timeout=(CONNECT_TIMEOUT, read_timeout))
            ms = round((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                data = r.json()
                if "error" in data:  # OpenRouter can return 200 with an error body
                    raise AIError(str(data["error"])[:200])
                runlog.event("ai_call", provider=provider, purpose=purpose, ok=True, ms=ms, attempt=attempt,
                             model=body.get("model"), usage=data.get("usage"))
                if config.LLM_MODE == "record":
                    config.REPLAYS.mkdir(exist_ok=True)
                    path.write_text(json.dumps({"provider": provider, "purpose": purpose, "response": data},
                                               ensure_ascii=False, indent=1))
                return data
            last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (400, 401, 402, 403, 422):  # will not get better by retrying
                break
        except (requests.RequestException, ValueError, AIError) as e:
            last_error = str(e)[:200]
        runlog.event("ai_call", provider=provider, purpose=purpose, ok=False, attempt=attempt, error=last_error)
    raise AIError(f"{provider}: {last_error}")


# ---------- OpenRouter (chat, vision, audio) ----------

def chat(messages: list, *, model: str, purpose: str, max_tokens: int = 800, response_format: dict | None = None) -> str:
    if not config.OPENROUTER_API_KEY and config.LLM_MODE != "replay":
        raise AIError("OPENROUTER_API_KEY is not set")
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if response_format:
        body["response_format"] = response_format
    if model.startswith("google/"):
        body["reasoning"] = {"effort": "low"}  # otherwise hidden reasoning eats max_tokens (seen in the model bake-off)
    data = _post("openrouter", OPENROUTER_URL, {"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"}, body, purpose)
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise AIError("malformed response")
    if not text.strip():
        raise AIError("empty response")
    return text


def parse_json(text: str) -> dict:
    """Models sometimes wrap JSON in ``` fences or add a sentence around it; take the outermost object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise AIError("no JSON object in reply")
    try:
        value = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as e:
        raise AIError(f"invalid JSON: {e}")
    if not isinstance(value, dict):
        raise AIError("JSON reply is not an object")
    return value


STR_OR_NULL = {"type": ["string", "null"]}
STR_LIST = {"type": "array", "items": {"type": "string"}}


def schema(required: list[str], **props) -> dict:
    """Small helper: an object schema with these required keys and property types."""
    return {"type": "object", "required": required, "properties": props}


def _check(value: dict, sch: dict) -> None:
    try:
        jsonschema.validate(value, sch)
    except jsonschema.ValidationError as e:
        where = "/".join(str(p) for p in e.absolute_path) or "top level"
        raise AIError(f"schema: {e.message} at {where}")


def _json_type(value) -> str:
    return {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}[type(value)]


def provider_schema(sch: dict) -> dict:
    """Our schema in the strict form providers enforce: every key required, no extra keys, explicit types."""
    if sch.get("type") == "object" or "properties" in sch:
        props = {k: provider_schema(v) for k, v in sch.get("properties", {}).items()}
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    out = {k: v for k, v in sch.items() if k not in ("minLength",)}
    if "enum" in out and "type" not in out:
        out["type"] = sorted({_json_type(v) for v in out["enum"]})
    if "items" in out:
        out["items"] = provider_schema(out["items"])
    return out


_no_structured: set[str] = set(config.NO_STRUCTURED_OUTPUT)  # these get our own validation only


def _chat_structured(messages, *, model, purpose, max_tokens, sch) -> str:
    """Ask the provider to enforce the schema (structured output); our own check runs on the result anyway."""
    if model in _no_structured:
        return chat(messages, model=model, purpose=purpose, max_tokens=max_tokens)
    rf = {"type": "json_schema", "json_schema": {"name": purpose.split(":")[0], "strict": True, "schema": provider_schema(sch)}}
    try:
        return chat(messages, model=model, purpose=purpose, max_tokens=max_tokens, response_format=rf)
    except AIError as e:
        if "HTTP 400" not in str(e):
            raise
        _no_structured.add(model)
        runlog.event("structured_output_rejected", model=model, purpose=purpose, error=str(e)[:200])
        return chat(messages, model=model, purpose=purpose, max_tokens=max_tokens)


def chat_json(messages: list, *, model: str, purpose: str, schema: dict, max_tokens: int = 800) -> dict:
    """Chat call that must return a JSON object matching `schema` (keys and types). Two layers:
    the provider enforces the schema while generating (structured output), and we validate the result ourselves.

    Wrong shape: one repair retry that tells the model exactly what was wrong; still wrong: AIError, which the
    caller turns into a fallback (second model, English text, or the pre-written reply and a human)."""
    text = _chat_structured(messages, model=model, purpose=purpose, max_tokens=max_tokens, sch=schema)
    try:
        value = parse_json(text)
        _check(value, schema)
        return value
    except AIError as first:
        runlog.event("ai_rubbish", purpose=purpose, error=str(first), reply=text[:500])
        repair = messages + [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"That reply was not valid ({first}). Reply with one JSON object only, "
                                                         f"with keys: {', '.join(schema.get('required', []))}."}]
        value = parse_json(_chat_structured(repair, model=model, purpose=purpose + ":repair", max_tokens=max_tokens, sch=schema))
        _check(value, schema)
        return value


def audio_part(path: Path, model: str) -> dict:
    """Ogg/Opus goes to Gemini as-is; OpenAI audio models need wav, converted with ffmpeg."""
    if model.startswith("openai/"):
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", "16000", tmp.name], check=True)
            data, fmt = Path(tmp.name).read_bytes(), "wav"
    else:
        data, fmt = path.read_bytes(), path.suffix.lstrip(".").lower() or "ogg"
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": fmt}}


def image_part(path: Path) -> dict:
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(
        path.suffix.lstrip(".").lower(), "image/png")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"}}


# ---------- TypeSafe Jev ----------

def jev(state: str, questions: dict, *, purpose: str) -> dict:
    if not config.TYPESAFE_API_KEY and config.LLM_MODE != "replay":
        raise AIError("TYPESAFE_API_KEY is not set")
    body = {"model": config.JEV_MODEL, "state": state, "questions": questions}
    data = _post("jev", JEV_URL, {"Authorization": f"Bearer {config.TYPESAFE_API_KEY}"}, body, purpose)
    answers = data.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise AIError("jev: answers missing")
    return answers
