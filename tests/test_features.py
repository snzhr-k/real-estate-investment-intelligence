"""Forward labels use the exact country and quarter without creating features."""

import math

import pandas as pd
import pytest

from reii.data.validation import DataValidationError
from reii.features.targets import make_forward_rent_target


def test_four_quarter_target_is_keyed_by_country_and_excludes_future_features() -> None:
    panel = pd.DataFrame(
        [
            ("AT", "2020-Q1", 100.0, 1.0),
            ("HU", "2021-Q1", 500.0, 2.0),
            ("AT", "2021-Q1", 110.0, 3.0),
            ("HU", "2020-Q1", 200.0, 4.0),
        ],
        columns=["country", "period", "rent_index", "gdp_growth"],
    )
    labels = make_forward_rent_target(panel)
    assert set(labels.columns) == {"country", "period", "target_rent_growth_4q"}
    actual = labels[(labels.country == "AT") & (labels.period == "2020-Q1")].iloc[0]
    assert actual.target_rent_growth_4q == pytest.approx(100 * math.log(1.1))
    assert pd.isna(
        labels[(labels.country == "AT") & (labels.period == "2021-Q1")]
        .iloc[0]
        .target_rent_growth_4q
    )


def test_target_does_not_treat_next_available_row_as_four_quarters() -> None:
    panel = pd.DataFrame(
        [
            ("AT", "2020-Q1", 100.0),
            ("AT", "2021-Q2", 120.0),
            ("HU", "2021-Q1", 140.0),
        ],
        columns=["country", "period", "rent_index"],
    )
    labels = make_forward_rent_target(panel)
    assert labels.target_rent_growth_4q.isna().all()
    with pytest.raises(DataValidationError, match="Duplicate"):
        make_forward_rent_target(pd.concat([panel, panel.iloc[[0]]]))
