"""E-mail notifications: never raise, only send when configured, right message per gate outcome."""
import smtplib

import pytest

from mlops import notify
from mlops.registry import promote
from mlops.training.quality_gate import GateDecision

CONFIG = {"NOTIFY_SMTP_USER": "sender@example.com", "NOTIFY_SMTP_PASSWORD": "app-password",
          "NOTIFY_EMAIL_TO": "a@example.com, b@example.com"}


class FakeSMTP:
    sent: list = []
    fail = False

    def __init__(self, host, port, context=None, timeout=None):
        self.address = (host, port)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def login(self, user, password):
        if FakeSMTP.fail:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    def send_message(self, msg):
        FakeSMTP.sent.append((self.address, msg))


@pytest.fixture
def smtp(monkeypatch):
    for key in (*CONFIG, "NOTIFY_SMTP_HOST", "NOTIFY_SMTP_PORT"):
        monkeypatch.delenv(key, raising=False)
    FakeSMTP.sent, FakeSMTP.fail = [], False
    monkeypatch.setattr(notify.smtplib, "SMTP_SSL", FakeSMTP)
    return FakeSMTP


def configure(monkeypatch):
    for key, value in CONFIG.items():
        monkeypatch.setenv(key, value)


def test_not_configured_only_logs(smtp):
    assert notify.send("churn v2 is waiting for approval") is False
    assert smtp.sent == []


def test_configured_sends_to_every_recipient_over_gmail_ssl(smtp, monkeypatch):
    configure(monkeypatch)
    assert notify.send("churn v2 is waiting for approval", "details") is True
    (address, msg), = smtp.sent
    assert address == ("smtp.gmail.com", 465)
    assert msg["Subject"] == "[MLOps] churn v2 is waiting for approval"
    assert msg["To"] == "a@example.com, b@example.com"
    assert msg.get_content().strip() == "details"


def test_smtp_error_never_raises(smtp, monkeypatch):
    configure(monkeypatch)
    smtp.fail = True
    assert notify.send("anything") is False


def test_cli_always_exits_zero(smtp):
    assert notify.main(["subject", "body"]) == 0
    assert notify.main([]) == 2


@pytest.mark.parametrize(
    ("stage", "accepted", "subject"),
    [
        ("gate1", False, "churn v7 rejected by Gate 1"),
        ("gate1", True, None),  # silent: the Gate 2 e-mail follows
        ("gate2", True, "churn v7 is waiting for approval"),
        ("gate2", False, "churn v7 rejected by Gate 2"),
        ("promote", True, "churn v7 is now in production"),
        ("promote", False, "churn v7 promotion refused"),
    ],
)
def test_promote_cli_mails_the_outcome_a_person_acts_on(stage, accepted, subject, smtp, monkeypatch):
    configure(monkeypatch)
    result = promote.PromotionResult(stage, GateDecision(accepted, ["reason one"]), "7", "6")
    promote._notify_result("churn", stage, result)
    subjects = [msg["Subject"] for _, msg in smtp.sent]
    assert subjects == ([] if subject is None else [notify.SUBJECT_PREFIX + subject])
    if stage == "gate2" and accepted:
        assert "promote_dag" in smtp.sent[0][1].get_content()
