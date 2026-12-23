import logging
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)
_POOL = ThreadPoolExecutor(max_workers=4)
DB_PATH = Path(__file__).parent / "tickets.db"

# ---- argument models: describe what inputs a tool accepts: the field names, types, and rules (like min/max length or allowed values). ----


class WeatherArgs(BaseModel):
    city: str = Field(min_length=1, description="City name")


class SearchNotesArgs(BaseModel):
    query: str = Field(min_length=1, description="Keywords to search for")


class CreateTicketArgs(BaseModel):
    title: str = Field(
        min_length=3, max_length=120, description="Short summary of the issue"
    )
    priority: Literal["low", "medium", "high"] = Field(
        description="Ticket priority. Ask the user if they did not specify one."
    )
    description: str = Field(
        default="", max_length=2000, description="Optional details"
    )


class SlowArgs(BaseModel):
    seconds: float = Field(default=1, description="Seconds to sleep")


# ---- implementations (receive already-validated models) ----

WEATHER = {
    "bengaluru": "28C, partly cloudy",
    "hyderabad": "31C, sunny",
    "patna": "24C, hazy",
}
NOTES = [
    "Standup is at 10:30 every weekday.",
    "Project Alpha deadline moved to Jan 20.",
    "Renew the cloud credits before month end.",
    "Dentist appointment on Friday at 5 PM.",
]


def get_weather_mock(args: WeatherArgs) -> dict[str, str]:
    return {"city": args.city, "weather": WEATHER.get(args.city.lower(), "unknown")}


def search_notes(args: SearchNotesArgs) -> list[str]:
    words = args.query.lower().split()
    return [n for n in NOTES if any(w in n.lower() for w in words)]


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            priority TEXT NOT NULL,
            description TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    return conn


def create_ticket(args: CreateTicketArgs) -> dict[str, Any]:
    with closing(_conn()) as conn, conn:  # `conn` commits, `closing` closes
        cur = conn.execute(
            "INSERT INTO tickets (title, priority, description) VALUES (?, ?, ?)",
            (args.title, args.priority, args.description),
        )
        return {"ticket_id": cur.lastrowid, "status": "created"}


def slow_tool(args: SlowArgs) -> str:
    time.sleep(args.seconds)
    return "done"


# ---- registry ----


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], Any]
    timeout_s: float = 5.0


REGISTRY: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "get_weather_mock",
            "Get current weather for a city. Use when the user asks about weather.",
            WeatherArgs,
            get_weather_mock,
        ),
        Tool(
            "search_notes",
            "Search the user's personal notes by keyword. Use for schedules, deadlines or reminders.",
            SearchNotesArgs,
            search_notes,
        ),
        Tool(
            "create_ticket",
            "Create a support ticket. This WRITES data, so only call it when the user explicitly asks to create or open a ticket.",
            CreateTicketArgs,
            create_ticket,
        ),
        Tool(
            "slow_tool",
            "Sleeps for a number of seconds. For testing only.",
            SlowArgs,
            slow_tool,
            timeout_s=1.0,
        ),
    ]
}


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors():
        field = ".".join(str(p) for p in e["loc"]) or "input"
        parts.append(f"{field}: {e['msg']}")
    return "; ".join(parts)


def run_tool_safely(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Never raises. Always returns a dict the model can read."""
    tool = REGISTRY.get(name)
    if tool is None:
        return {
            "ok": False,
            "error_type": "unknown_tool",
            "error": f"Unknown tool '{name}'. Available tools: {list(REGISTRY)}",
        }

    try:
        args = tool.args_model.model_validate(arguments)
    except ValidationError as exc:
        return {
            "ok": False,
            "error_type": "invalid_arguments",
            "error": _format_validation_error(exc),
        }

    future = _POOL.submit(tool.fn, args)
    try:
        result = future.result(timeout=tool.timeout_s)
    except FuturesTimeout:
        return {
            "ok": False,
            "error_type": "timeout",
            "error": f"Tool '{name}' took longer than {tool.timeout_s}s.",
        }
    except Exception as exc:
        logger.exception("Tool %s failed", name)  # full details go to YOUR logs
        return {
            "ok": False,
            "error_type": "tool_failed",
            "error": f"Tool '{name}' failed ({type(exc).__name__}).",  # short message for the model
        }
    return {"ok": True, "result": result}


def execute_tool(name: str, arguments: dict[str, Any]) -> Any:
    """Validate arguments against the tool's Pydantic model, then run it."""
    tool = REGISTRY.get(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}. Available: {list(REGISTRY)}")
    args = tool.args_model.model_validate(arguments)
    return tool.fn(args)


# ---- schema converters (one per provider) ----


def _clean_for_gemini(node: Any) -> Any:
    """Strip JSON Schema keys Gemini doesn't accept, but keep real field names."""
    if isinstance(node, dict):
        drop = {"title", "default", "$defs", "additionalProperties"}
        cleaned = {}
        for key, value in node.items():
            if key in drop:
                continue
            if key == "properties" and isinstance(value, dict):
                # Keys here are YOUR field names (e.g. "title"). Keep them all.
                cleaned[key] = {
                    name: _clean_for_gemini(spec) for name, spec in value.items()
                }
            else:
                cleaned[key] = _clean_for_gemini(value)
        return cleaned
    if isinstance(node, list):
        return [_clean_for_gemini(x) for x in node]
    return node


def gemini_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": t.description,
            "parameters": _clean_for_gemini(t.args_model.model_json_schema()),
        }
        for t in REGISTRY.values()
    ]
