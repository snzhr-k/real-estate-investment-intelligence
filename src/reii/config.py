"""Minimal environment-based application configuration."""

import logging
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Settings that can be selected before starting an application."""

    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        """Read and validate the optional logging level from the environment."""
        level = os.environ.get("REII_LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Invalid REII_LOG_LEVEL: {level!r}")
        return cls(log_level=level)


def configure_logging(settings: Settings) -> None:
    """Configure logging explicitly at an application's entry point."""
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
