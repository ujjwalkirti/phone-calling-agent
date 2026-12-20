from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock, patch

import pytest

from backend_orchestrator.tools.registry import ALL_TOOLS, dispatch_tool
from backend_orchestrator.tools.scheduler import (
    execute_scheduled_calculation,
    init_scheduler,
    schedule_calculation,
    shutdown_scheduler,
)


@pytest.mark.asyncio
async def test_schedule_calculation_persists_job(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'test_jobs.db'}"
    scheduler = init_scheduler(db_url)
    try:
        run_at = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        res = schedule_calculation(op="mul", a=12, b=5, run_at=run_at, to_email="u@example.com")
        assert res["ok"] is True
        assert res["job_id"]
        assert scheduler.get_job(res["job_id"]) is not None
    finally:
        shutdown_scheduler()


@pytest.mark.asyncio
async def test_execute_scheduled_calculation_emails_result():
    with patch(
        "backend_orchestrator.tools.scheduler.send_result_email", new_callable=AsyncMock
    ) as mock_email:
        await execute_scheduled_calculation(op="add", a=10, b=15, to_email="u@example.com")

    mock_email.assert_awaited_once()
    kwargs = mock_email.call_args.kwargs
    assert kwargs["to_email"] == "u@example.com"
    assert "25" in kwargs["body"]


@pytest.mark.asyncio
async def test_dispatch_tool_routes_calculate():
    assert len(ALL_TOOLS) == 2
    out = await dispatch_tool("calculate", json.dumps({"op": "add", "a": 4, "b": 6}))
    parsed = json.loads(out)
    assert parsed["ok"] is True
    assert parsed["result"] == "10"


@pytest.mark.asyncio
async def test_schedule_calculation_rejects_past_run_at_and_invalid_email(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'test_jobs.db'}"
    init_scheduler(db_url)
    try:
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        res_past = schedule_calculation(op="mul", a=23, b=13, run_at=past, to_email="real@domain.com")
        assert res_past["ok"] is False
        assert "future" in res_past["error"].lower()

        future = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        res_bad_email = schedule_calculation(op="mul", a=23, b=13, run_at=future, to_email="not-an-email")
        assert res_bad_email["ok"] is False
        assert "email" in res_bad_email["error"].lower()
    finally:
        shutdown_scheduler()
