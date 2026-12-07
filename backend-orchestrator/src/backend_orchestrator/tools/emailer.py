"""Async Gmail SMTP sender using an App Password."""

from email.message import EmailMessage

import aiosmtplib

from backend_orchestrator.config import settings


async def send_result_email(
    to_email: str,
    subject: str,
    body: str,
    gmail_address: str | None = None,
    gmail_app_password: str | None = None,
) -> None:
    """Send a plain-text email via Gmail SMTP (STARTTLS on port 587)."""
    sender = gmail_address if gmail_address is not None else settings.gmail_address
    password = gmail_app_password if gmail_app_password is not None else settings.gmail_app_password

    if not sender or not password:
        raise ValueError("Gmail credentials (GMAIL_ADDRESS / GMAIL_APP_PASSWORD) are not configured.")

    message = EmailMessage()
    message["From"] = sender
    message["To"] = to_email
    message["Subject"] = subject
    message.set_content(body)

    await aiosmtplib.send(
        message,
        hostname="smtp.gmail.com",
        port=587,
        start_tls=True,
        username=sender,
        password=password,
    )
