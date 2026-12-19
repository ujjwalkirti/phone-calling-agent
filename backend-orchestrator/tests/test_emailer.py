from unittest.mock import AsyncMock, patch

import pytest

from backend_orchestrator.tools.emailer import send_result_email


@pytest.mark.asyncio
async def test_send_result_email_uses_gmail_smtp():
    with patch("backend_orchestrator.tools.emailer.aiosmtplib.send", new_callable=AsyncMock) as mock_send:
        await send_result_email(
            to_email="user@example.com",
            subject="Scheduled Calculation Result",
            body="25 * 4 = 100",
            gmail_address="sender@gmail.com",
            gmail_app_password="abcd efgh ijkl mnop",
        )

    mock_send.assert_awaited_once()
    msg = mock_send.call_args.args[0]
    kwargs = mock_send.call_args.kwargs
    assert msg["To"] == "user@example.com"
    assert msg["From"] == "sender@gmail.com"
    assert msg["Subject"] == "Scheduled Calculation Result"
    assert kwargs["hostname"] == "smtp.gmail.com"
    assert kwargs["port"] == 587
    assert kwargs["start_tls"] is True


@pytest.mark.asyncio
async def test_send_result_email_raises_without_credentials():
    with pytest.raises(ValueError, match="Gmail credentials"):
        await send_result_email(
            to_email="user@example.com",
            subject="Test",
            body="Body",
            gmail_address="",
            gmail_app_password="",
        )
