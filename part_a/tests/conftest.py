import pytest

from common import config, llm
from part_a import store


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """Every test: its own database, replay mode (no network, no keys), a pinned Thursday-morning clock."""
    monkeypatch.setattr(config, "LLM_MODE", "replay")
    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setenv("CHS_NOW", "2026-12-03T10:30:00+04:00")
    llm.simulate_outage.clear()
    store.connect(str(tmp_path / "test.sqlite"))
    yield
    llm.simulate_outage.clear()
