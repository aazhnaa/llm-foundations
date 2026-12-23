import sqlite3
import time

import tools
from pydantic import BaseModel
from tools import REGISTRY, Tool, run_tool_safely


def test_unknown_tool():
    out = run_tool_safely("delete_ticket", {})
    assert out["ok"] is False
    assert out["error_type"] == "unknown_tool"


def test_invalid_arguments_lists_both_problems():
    out = run_tool_safely("create_ticket", {"title": "x", "priority": "urgent"})
    assert out["error_type"] == "invalid_arguments"
    assert "title" in out["error"]
    assert "priority" in out["error"]


def test_missing_required_argument():
    out = run_tool_safely("get_weather_mock", {})
    assert out["error_type"] == "invalid_arguments"


def test_weather_ok():
    out = run_tool_safely("get_weather_mock", {"city": "Patna"})
    assert out["ok"] is True
    assert out["result"]["weather"] == "24C, hazy"


def test_create_ticket_writes_one_row():
    out = run_tool_safely(
        "create_ticket", {"title": "Printer broken", "priority": "low"}
    )
    assert out["ok"] is True
    with sqlite3.connect(tools.DB_PATH) as conn:
        rows = conn.execute("SELECT title, priority FROM tickets").fetchall()
    assert rows == [("Printer broken", "low")]


def test_duplicate_calls_create_duplicate_rows():
    """Documents a KNOWN problem. Fix comes with idempotency keys in Week 2."""
    args = {"title": "Login fails", "priority": "high"}
    run_tool_safely("create_ticket", args)
    run_tool_safely("create_ticket", args)
    with sqlite3.connect(tools.DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    assert count == 2


def test_timeout(monkeypatch):
    class SlowArgs(BaseModel):
        pass

    def slow(_args):
        time.sleep(1.5)
        return "done"

    slow_tool = Tool("slow_tool", "test only", SlowArgs, slow, timeout_s=0.2)
    monkeypatch.setitem(REGISTRY, "slow_tool", slow_tool)
    out = run_tool_safely("slow_tool", {})
    assert out["error_type"] == "timeout"


def test_tool_crash_returns_short_error(monkeypatch):
    class Args(BaseModel):
        pass

    def boom(_args):
        raise RuntimeError("secret path /home/me/db")

    monkeypatch.setitem(REGISTRY, "boom", Tool("boom", "test only", Args, boom))
    out = run_tool_safely("boom", {})
    assert out["error_type"] == "tool_failed"
    assert "secret path" not in out["error"]  # details must not leak to the model
