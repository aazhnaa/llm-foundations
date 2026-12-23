import os

import pytest
import tools

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test gets its own empty database file."""
    monkeypatch.setattr(tools, "DB_PATH", tmp_path / "test_tickets.db")
