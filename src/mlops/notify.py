"""E-mail notifications for events a person should know about (gates, approval, rollback, retraining, failures).

Standard library only: it runs in the ML venv and, through the CLI, from Airflow's failure callback.
Configured from the environment (`.env`, never committed):
    NOTIFY_SMTP_USER      sender account, e.g. a project Gmail address
    NOTIFY_SMTP_PASSWORD  its Gmail App Password (16 characters; needs 2-step verification on that account)
    NOTIFY_EMAIL_TO       recipient(s), comma-separated
    NOTIFY_SMTP_HOST / NOTIFY_SMTP_PORT  default smtp.gmail.com / 465 (SSL)
Not configured -> the message is only logged. A send error is logged and never fails the caller:
a notification must not break training, promotion or rollback.

CLI:  python -m mlops.notify "subject" ["body"]
"""
from __future__ import annotations

import logging
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage

log = logging.getLogger(__name__)
SUBJECT_PREFIX = "[MLOps] "


def _settings() -> dict | None:
    user = os.getenv("NOTIFY_SMTP_USER", "").strip()
    password = os.getenv("NOTIFY_SMTP_PASSWORD", "").strip()
    to = [a.strip() for a in os.getenv("NOTIFY_EMAIL_TO", "").split(",") if a.strip()]
    if not (user and password and to):
        return None
    return {
        "user": user,
        "password": password,
        "to": to,
        "host": os.getenv("NOTIFY_SMTP_HOST", "smtp.gmail.com"),
        "port": int(os.getenv("NOTIFY_SMTP_PORT", "465")),
    }


def send(subject: str, body: str = "") -> bool:
    """Send one e-mail. Returns True if it was handed to the SMTP server, False otherwise (never raises)."""
    subject = SUBJECT_PREFIX + subject
    try:
        settings = _settings()
    except ValueError:
        log.warning("NOTIFY_SMTP_PORT is not a number; notification not sent: %s", subject)
        return False
    if settings is None:
        log.info("Notification (e-mail not configured): %s", subject)
        return False
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings["user"]
    msg["To"] = ", ".join(settings["to"])
    msg.set_content(body or subject)
    try:
        with smtplib.SMTP_SSL(settings["host"], settings["port"], context=ssl.create_default_context(),
                              timeout=20) as smtp:
            smtp.login(settings["user"], settings["password"])
            smtp.send_message(msg)
    except (smtplib.SMTPException, OSError) as exc:
        log.warning("Notification e-mail failed (%s): %s", type(exc).__name__, subject)
        return False
    log.info("Notification e-mail sent: %s", subject)
    return True


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m mlops.notify SUBJECT [BODY]")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    send(args[0], args[1] if len(args) > 1 else "")
    return 0  # never fail the caller


if __name__ == "__main__":
    sys.exit(main())
