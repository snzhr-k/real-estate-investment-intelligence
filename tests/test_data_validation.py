"""Exercise malformed observations, missing cells and JSON-stat status flags."""

import math

import pandas as pd
import pytest

from reii.data.catalog import SOURCES
from reii.data.jsonstat import parse_jsonstat
from reii.data.validation import (
    DataValidationError,
    complete_grid,
    validate_country,
    validate_observations,
    validate_period,
)


def rent_cube() -> dict:
    """Two months for one country, with the second value missing but flagged."""
    categories = {
        "freq": ["M"],
        "unit": ["I25"],
        "coicop18": ["CP0411"],
        "geo": ["AT"],
        "time": ["2010-01", "2010-02"],
    }
    return {
        "class": "dataset",
        "version": "2.0",
        "id": list(categories),
        "size": [1, 1, 1, 1, 2],
        "dimension": {
            k: {"category": {"index": {v: i for i, v in enumerate(vs)}}}
            for k, vs in categories.items()
        },
        "value": {"0": 101.0},
        "status": {"0": "p", "1": "u"},
    }


def test_country_and_period_validation() -> None:
    validate_country("HU")
    validate_period("2024-Q4", "Q")
    with pytest.raises(DataValidationError):
        validate_country("Hungary")
    for period in ("2024-Q0", "2024-Q5", "2024Q1", "2024-13"):
        with pytest.raises(DataValidationError):
            validate_period(period, "Q")


def test_status_only_cells_and_missing_grid_are_preserved() -> None:
    frame = parse_jsonstat(rent_cube(), SOURCES[0])
    assert frame.loc[0, "flag"] == "p"
    assert pd.isna(frame.loc[1, "value"])
    assert frame.loc[1, "flag"] == "u"
    full = complete_grid(frame, ["AT"], ["2010-01", "2010-02", "2010-03"])
    assert full["value"].isna().sum() == 2
    assert pd.isna(full.loc[2, "flag"])


def test_rejects_duplicate_invalid_or_nonpositive_values() -> None:
    frame = pd.DataFrame([{"country": "HU", "period": "2010-Q1", "value": 1, "flag": None}])
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_observations(pd.concat([frame, frame]), "Q", positive=True)
    for value in (0, -2, "bad", True, math.inf):
        bad = frame.copy()
        bad["value"] = bad["value"].astype(object)
        bad.loc[0, "value"] = value
        with pytest.raises(DataValidationError):
            validate_observations(bad, "Q", positive=True)


def test_rejects_wrong_selectors_and_invalid_jsonstat() -> None:
    cube = rent_cube()
    cube["dimension"]["unit"]["category"]["index"] = {"I15": 0}
    with pytest.raises(DataValidationError, match="selector"):
        parse_jsonstat(cube, SOURCES[0])
    cube = rent_cube()
    cube["value"]["0"] = math.nan
    with pytest.raises(DataValidationError, match="Non-finite"):
        parse_jsonstat(cube, SOURCES[0])
