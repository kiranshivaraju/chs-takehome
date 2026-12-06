"""Settings shared by Part A and Part B. Everything tunable lives here, read from the environment."""
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_A = ROOT / "sample_data" / "partA"
DATA_B = Path(os.environ.get("CHS_PARTB_DATA", ROOT / "sample_data" / "partB"))  # the night the review page triages
RUNS = ROOT / "runs"
REPLAYS = ROOT / "replays"
DUBAI = ZoneInfo("Asia/Dubai")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
TYPESAFE_API_KEY = os.environ.get("TYPESAFE_API_KEY", "").strip()
LLM_MODE = os.environ.get("CHS_LLM_MODE", "live").strip().lower()  # live | record | replay

# Models, chosen by measurement (scripts/model_bakeoff.py, eval/)
CHAT_MODEL = os.environ.get("CHS_CHAT_MODEL", "google/gemini-3.8-flash")
AUDIO_MODEL = os.environ.get("CHS_AUDIO_MODEL", "openai/gpt-audio-mini")
AUDIO_FALLBACK_MODEL = os.environ.get("CHS_AUDIO_FALLBACK_MODEL", "google/gemini-3.8-flash")
JEV_MODEL = os.environ.get("CHS_JEV_MODEL", "jev-latest")
# Models whose provider rejects structured output (json_schema). Tested 2026-12-05: OpenAI answered
# "'response_format' of type 'json_schema' is not supported with this model". Our own schema check still applies.
NO_STRUCTURED_OUTPUT = {"openai/gpt-audio-mini"}

# Conversation rules
QUIET_SECONDS = float(os.environ.get("CHS_QUIET_SECONDS", "10"))
BATCH_CAP_SECONDS = float(os.environ.get("CHS_BATCH_CAP_SECONDS", "45"))
BATCH_AI_BUDGET_SECONDS = float(os.environ.get("CHS_AI_BUDGET_SECONDS", "60"))  # then the pre-written reply
MAX_QUESTION_ROUNDS = 3
MAX_UNCLEAR_STREAK = 2
CUSTOMER_SILENCE_MINUTES = float(os.environ.get("CHS_SILENCE_MINUTES", "30"))
JEV_URGENCY_MIN_CONFIDENCE = 0.75
JEV_SAFETY_UNSURE = (0.25, 0.75)

# Fictional desk details from service_policy.md
EMERGENCY_LINE = "+971 4 000 0000"
DESK_DAYS = {0, 1, 2, 3, 4}  # Mon-Fri
DESK_HOURS = (8, 17)


def now() -> datetime:
    """Current Dubai time. CHS_NOW (ISO 8601) pins the clock so scenario runs and replays are repeatable."""
    pinned = os.environ.get("CHS_NOW")
    if pinned:
        return datetime.fromisoformat(pinned).astimezone(DUBAI)
    return datetime.now(DUBAI)


def desk_open(at: datetime) -> bool:
    return at.weekday() in DESK_DAYS and DESK_HOURS[0] <= at.hour < DESK_HOURS[1]
