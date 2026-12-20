"""Deterministic calculator tool (never delegates math to the LLM)."""

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
import math
from typing import Any

SUPPORTED_OPS = ("add", "sub", "mul", "div", "pow", "mod", "sqrt")

CALCULATOR_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Perform an exact arithmetic calculation using the system calculator. "
            "Always use this tool for any math instead of computing in your head."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": list(SUPPORTED_OPS),
                    "description": "Arithmetic operation to perform.",
                },
                "a": {"type": "number", "description": "First operand."},
                "b": {
                    "type": "number",
                    "description": "Second operand (not required for sqrt).",
                },
                "precision": {
                    "type": "integer",
                    "description": "Optional decimal places to round the result to (default 6).",
                },
            },
            "required": ["op", "a"],
        },
    },
}


def _format_decimal(value: Decimal, precision: int = 6) -> str:
    quant = Decimal(10) ** -precision
    rounded = value.quantize(quant, rounding=ROUND_HALF_UP).normalize()
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def calculate(
    op: str,
    a: float | str,
    b: float | str | None = None,
    precision: int | None = None,
) -> dict[str, Any]:
    """Execute a fixed deterministic arithmetic operation."""
    if op not in SUPPORTED_OPS:
        return {"ok": False, "error": f"Unsupported operation: {op}"}

    effective_precision = 6 if precision is None else max(0, min(int(precision), 15))

    try:
        da = Decimal(str(a))
        db = Decimal(str(b)) if b is not None else None
    except InvalidOperation as exc:
        return {"ok": False, "error": f"Invalid number: {exc}"}

    if op == "sqrt":
        if da < 0:
            return {"ok": False, "error": "Cannot take square root of a negative number."}
        return {
            "ok": True,
            "op": op,
            "result": _format_decimal(Decimal(str(math.sqrt(float(da)))), effective_precision),
        }

    if db is None:
        return {"ok": False, "error": f"Operation '{op}' requires two operands."}

    if op == "add":
        res = da + db
    elif op == "sub":
        res = da - db
    elif op == "mul":
        res = da * db
    elif op == "div":
        if db == 0:
            return {"ok": False, "error": "Division by zero is not allowed."}
        res = da / db
    elif op == "pow":
        res = Decimal(str(math.pow(float(da), float(db))))
    elif op == "mod":
        if db == 0:
            return {"ok": False, "error": "Modulo by zero is not allowed."}
        res = da % db
    else:
        return {"ok": False, "error": f"Unsupported operation: {op}"}

    return {
        "ok": True,
        "op": op,
        "a": str(da),
        "b": str(db),
        "result": _format_decimal(res, effective_precision),
    }
