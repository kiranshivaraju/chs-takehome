"""Run log: one JSONL file per run, so a reviewer can replay what happened step by step.

Any code can call `event(...)`; it writes to the run started with `start(...)` in the current context
(the worker starts one per processed batch, the scenario runner one per scenario).
"""
import contextvars
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config

_current: contextvars.ContextVar = contextvars.ContextVar("runlog", default=None)
MAX_FIELD = 2000  # long strings (base64 media, prompts) are cut so logs stay readable


def _trim(value):
    if isinstance(value, str) and len(value) > MAX_FIELD:
        return value[:MAX_FIELD] + f"... [{len(value)} chars]"
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_trim(v) for v in value]
    return value


class RunLog:
    def __init__(self, name: str):
        stamp = datetime.now(timezone.utc)
        self.path = config.RUNS / "logs" / stamp.strftime("%Y%m%d") / f"{stamp.strftime('%H%M%S_%f')}_{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, name: str, /, **data) -> None:
        row = {"at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": name, **_trim(data)}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def start(name: str) -> RunLog:
    log = RunLog(name)
    _current.set(log)
    return log


def event(name: str, /, **data) -> None:
    log = _current.get()
    if log is not None:
        log.event(name, **data)


def current_path() -> Path | None:
    log = _current.get()
    return log.path if log else None
