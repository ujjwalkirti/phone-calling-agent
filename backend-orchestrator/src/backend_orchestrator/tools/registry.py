"""Tool schemas and async dispatcher for LLM tool calling."""

import json
from typing import Any

from backend_orchestrator.tools.calculator import CALCULATOR_TOOL_SCHEMA, calculate
from backend_orchestrator.tools.scheduler import SCHEDULE_TOOL_SCHEMA, schedule_calculation

ALL_TOOLS: list[dict[str, Any]] = [
    CALCULATOR_TOOL_SCHEMA,
    SCHEDULE_TOOL_SCHEMA,
]


async def dispatch_tool(name: str, arguments_json: str) -> str:
    """Execute a named tool with JSON arguments and return a JSON string."""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"Invalid tool arguments JSON: {exc}"})

    if name == "calculate":
        result = calculate(**args)
    elif name == "schedule_calculation":
        result = schedule_calculation(**args)
    else:
        result = {"ok": False, "error": f"Unknown tool: {name}"}

    return json.dumps(result)
