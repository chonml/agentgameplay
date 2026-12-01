"""Every test writes its decision log and spend ledger under its own temporary directory.

Some tests run the real worker with the real agent (``agent.agent:create_agent``), whose
router writes a result line at the end of each game; without this they would append fake
games to the project's real ``.logs/decisions.jsonl`` (and could touch the real ledger).
Environment variables win over ``.env`` (``load_dotenv`` never overrides them).
"""

import pytest


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("WOLF_LOG_PATH", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setenv("WOLF_LEDGER_PATH", str(tmp_path / "ledger.sqlite3"))
