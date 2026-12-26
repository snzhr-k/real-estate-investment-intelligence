"""Validation for the pilot's geography, periods, observations and coverage."""

import math
import re
from collections.abc import Iterable
from numbers import Real

import pandas as pd

from reii.data.catalog import COUNTRIES


class DataValidationError(ValueError):
    """Source or processed data violated a required invariant."""


def validate_country(value: str) -> None:
    if value not in COUNTRIES:
        raise DataValidationError(f"Unexpected country code: {value!r}")


def validate_period(value: str, frequency: str) -> None:
    pattern = r"\d{4}-(?:0[1-9]|1[0-2])" if frequency == "M" else r"\d{4}-Q[1-4]"
    if (
        frequency not in {"M", "Q"}
        or not isinstance(value, str)
        or not re.fullmatch(pattern, value)
    ):
        raise DataValidationError(f"Invalid {frequency} period: {value!r}")


def validate_observations(frame: pd.DataFrame, frequency: str, positive: bool) -> None:
    """Reject invalid keys and values, while retaining missing and flagged observations."""
    required = {"country", "period", "value", "flag"}
    if not required.issubset(frame.columns):
        raise DataValidationError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if frame.duplicated(["country", "period"]).any():
        raise DataValidationError("Duplicate country-period observations")
    for country, period, value, flag in frame[["country", "period", "value", "flag"]].itertuples(
        index=False, name=None
    ):
        validate_country(country)
        validate_period(period, frequency)
        if not pd.isna(flag) and (not isinstance(flag, str) or not flag.strip()):
            raise DataValidationError(f"Invalid observation flag: {flag!r}")
        if pd.isna(value):
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise DataValidationError(f"Invalid numeric observation: {value!r}")
        if positive and value <= 0:
            raise DataValidationError(f"Index must be positive: {value!r}")


def expected_periods(start: str, end: str, frequency: str) -> list[str]:
    validate_period(start, frequency)
    validate_period(end, frequency)
    periods = pd.period_range(start, end, freq=frequency)
    return [p.strftime("%Y-%m") if frequency == "M" else f"{p.year}-Q{p.quarter}" for p in periods]


def complete_grid(
    frame: pd.DataFrame, countries: Iterable[str], periods: Iterable[str]
) -> pd.DataFrame:
    """Represent absent source cells explicitly as missing without imputing values."""
    country_list, period_list = list(countries), list(periods)
    index = pd.MultiIndex.from_product([country_list, period_list], names=["country", "period"])
    observed = frame.set_index(["country", "period"])
    if not observed.index.is_unique or not observed.index.isin(index).all():
        raise DataValidationError("Duplicate or out-of-scope country-period keys")
    return observed.reindex(index).reset_index()
