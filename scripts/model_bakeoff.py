"""One-off check: does the OpenRouter key work, and which model transcribes the voice notes best?

Runs every voice note through each candidate audio model, one image through a vision model,
and one multilingual text reply. Writes raw results to eval/results/model_bakeoff.json.
Usage: .venv/bin/python scripts/model_bakeoff.py
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sample_data" / "partA"
OUT = ROOT / "eval" / "results"
load_dotenv(ROOT / ".env")
KEY = os.environ.get("OPENROUTER_API_KEY")
URL = "https://openrouter.ai/api/v1/chat/completions"

AUDIO_MODELS = ["google/gemini-3.8-flash", "google/gemini-3.5-flash-lite", "openai/gpt-audio-mini"]
VISION_MODEL = "google/gemini-3.8-flash"

TRANSCRIBE_PROMPT = (
    "This is a WhatsApp voice note sent to an HVAC service desk. Return JSON only with keys: "
    "language (ISO 639-1 code of the spoken language, or null), transcript_original (verbatim, in the "
    "original script), transcript_en (English translation), intelligible (true/false; false if you cannot "
    "make out meaningful speech). Do not guess words you cannot hear."
)


def call(model: str, content: list) -> dict:
    t0 = time.time()
    r = requests.post(
        URL,
        headers={"Authorization": f"Bearer {KEY}"},
        json={"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 800},
        timeout=120,
    )
    dt = round(time.time() - t0, 1)
    if r.status_code != 200:
        return {"model": model, "error": f"HTTP {r.status_code}: {r.text[:300]}", "seconds": dt}
    j = r.json()
    return {
        "model": model,
        "seconds": dt,
        "text": j["choices"][0]["message"]["content"],
        "usage": j.get("usage"),
    }


def audio_part(path: Path, model: str) -> dict:
    # OpenAI audio models accept wav/mp3, Gemini accepts ogg directly. Convert only when needed.
    if model.startswith("openai/"):
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", "16000", tmp.name], check=True)
            data, fmt = Path(tmp.name).read_bytes(), "wav"
    else:
        data, fmt = path.read_bytes(), "ogg"
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": fmt}}


def main() -> None:
    if not KEY:
        sys.exit("OPENROUTER_API_KEY missing from .env")
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"audio": [], "vision": None, "text": None}

    for f in sorted((DATA / "audio").glob("*.ogg")):
        for m in AUDIO_MODELS:
            res = call(m, [{"type": "text", "text": TRANSCRIBE_PROMPT}, audio_part(f, m)])
            res["file"] = f.name
            results["audio"].append(res)
            print(f"\n=== {f.name} | {m} ({res['seconds']}s)\n{res.get('text') or res.get('error')}")

    img = DATA / "images" / "S4_controller_alarm.png"
    b64 = base64.b64encode(img.read_bytes()).decode()
    results["vision"] = call(VISION_MODEL, [
        {"type": "text", "text": "Read this equipment photo. Return JSON only: serial, model, error_codes (list), status, other_text."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ])
    print(f"\n=== VISION {img.name}\n{results['vision'].get('text') or results['vision'].get('error')}")

    results["text"] = call(VISION_MODEL, [{"type": "text", "text": (
        "You are a service desk assistant. Reply in Urdu, in one short WhatsApp message, to: "
        "'ہمارا ایئر کمپریسر بند ہو گیا ہے۔ کیا آپ آج دوپہر تین بجے تک انجینئر بھیج سکتے ہیں؟' "
        "Say the request for 3pm has been passed to the dispatcher who will confirm; do not promise any time."
    )}])
    print(f"\n=== TEXT (Urdu reply)\n{results['text'].get('text') or results['text'].get('error')}")

    (OUT / "model_bakeoff.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
