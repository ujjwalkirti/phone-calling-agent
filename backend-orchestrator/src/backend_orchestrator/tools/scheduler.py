"""Persistent SQLite-backed APScheduler for future calculations."""

from datetime import datetime, timezone
from typing import Any
import uuid

from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend_orchestrator.config import settings
from backend_orchestrator.tools.calculator import SUPPORTED_OPS, calculate
from backend_orchestrator.tools.emailer import send_result_email

_scheduler: AsyncIOScheduler | None = None

SCHEDULE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "schedule_calculation",
        "description": (
            "Schedule an arithmetic calculation to run at a future ISO-8601 datetime "
            "and email the exact result to the user."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": list(SUPPORTED_OPS)},
                "a": {"type": "number"},
                "b": {"type": "number"},
                "run_at": {
                    "type": "string",
                    "description": "Future ISO-8601 timestamp with timezone, e.g. 2026-12-06T14:30:00+05:30.",
                },
                "to_email": {"type": "string", "description": "Recipient email address."},
            },
            "required": ["op", "a", "run_at", "to_email"],
        },
    },
}


async def execute_scheduled_calculation(
    op: str, a: float, b: float | None, to_email: str
) -> None:
    """Job entrypoint: compute deterministically and send result via Gmail SMTP."""
    calc = calculate(op=op, a=a, b=b)
    if calc["ok"]:
        subject = f"Scheduled Calculation Result: {calc['result']}"
        body = f"Operation: {op}({a}, {b})\nResult: {calc['result']}\n"
    else:
        subject = "Scheduled Calculation Error"
        body = f"Operation: {op}({a}, {b})\nError: {calc['error']}\n"
    await send_result_email(to_email=to_email, subject=subject, body=body)


def init_scheduler(db_url: str | None = None) -> AsyncIOScheduler:
    """Initialize and start the global AsyncIOScheduler."""
    global _scheduler
    if _scheduler is not None:
        return _scheduler
    jobstores = {"default": SQLAlchemyJobStore(url=db_url or settings.scheduler_db_url)}
    _scheduler = AsyncIOScheduler(jobstores=jobstores, timezone=timezone.utc)
    _scheduler.start()
    return _scheduler


def shutdown_scheduler() -> None:
    """Stop the global scheduler if running."""
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None


def schedule_calculation(
    op: str,
    a: float,
    run_at: str,
    to_email: str,
    b: float | None = None,
) -> dict[str, Any]:
    """Persist and schedule a future calculation job."""
    if _scheduler is None:
        return {"ok": False, "error": "Scheduler is not initialized."}
    if op not in SUPPORTED_OPS:
        return {"ok": False, "error": f"Unsupported operation: {op}"}
    clean_email = (to_email or "").strip()
    if (
        "@" not in clean_email
        or "." not in clean_email.split("@", 1)[1]
        or clean_email.lower().startswith(("user@", "placeholder@", "your_email@", "email@"))
    ):
        return {
            "ok": False,
            "error": "A valid recipient email address is required; ask the user for their email.",
        }
    try:
        run_dt = datetime.fromisoformat(run_at)
    except ValueError as exc:
        return {"ok": False, "error": f"Invalid ISO-8601 datetime: {exc}"}

    if run_dt.tzinfo is None:
        run_dt = run_dt.replace(tzinfo=timezone.utc)
    if run_dt <= datetime.now(timezone.utc):
        return {"ok": False, "error": "run_at must be a future ISO-8601 datetime."}

    job_id = f"calc-{uuid.uuid4().hex[:12]}"
    _scheduler.add_job(
        execute_scheduled_calculation,
        trigger="date",
        run_date=run_dt,
        id=job_id,
        kwargs={"op": op, "a": a, "b": b, "to_email": to_email},
        replace_existing=True,
    )
    return {
        "ok": True,
        "job_id": job_id,
        "run_at": run_dt.isoformat(),
        "to_email": to_email,
    }
