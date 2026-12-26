"""Basic package and configuration checks."""

import logging

import pytest

import reii
from reii.config import Settings, configure_logging


def test_package_imports() -> None:
    assert reii.__name__ == "reii"


def test_settings_default_and_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REII_LOG_LEVEL", raising=False)
    assert Settings.from_env().log_level == "INFO"
    monkeypatch.setenv("REII_LOG_LEVEL", "debug")
    assert Settings.from_env().log_level == "DEBUG"


def test_settings_reject_invalid_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REII_LOG_LEVEL", "verbose")
    with pytest.raises(ValueError, match="Invalid REII_LOG_LEVEL"):
        Settings.from_env()


def test_configure_logging_uses_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
    configure_logging(Settings(log_level="DEBUG"))
    assert calls[0]["level"] == "DEBUG"
