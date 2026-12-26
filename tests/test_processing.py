"""Check monthly completeness, flags and stable-key panel joins."""

import json

import pandas as pd
import pytest

from reii.data.catalog import COUNTRIES, END_QUARTER, START_QUARTER, SourceSpec
from reii.data.processing import build_panel, process_quarterly, process_rents
from reii.data.validation import DataValidationError, expected_periods


def test_monthly_aggregation_requires_three_values_and_preserves_flags() -> None:
    spec = SourceSpec("rent", "prc_hicp_minr", "M", {"unit": "I25"}, "2010-01", "2010-06")
    frame = pd.DataFrame(
        [
            ("AT", "2010-01", 100.0, None),
            ("AT", "2010-02", 103.0, "p"),
            ("AT", "2010-03", 106.0, None),
            ("AT", "2010-04", 109.0, None),
            ("AT", "2010-05", None, "u"),
        ],
        columns=["country", "period", "value", "flag"],
    )
    monthly, quarterly = process_rents(frame, spec, ["AT"])
    assert len(monthly) == 6
    assert quarterly.loc[0, "rent_index"] == 103
    assert json.loads(quarterly.loc[0, "rent_flags"]) == {"2010-02": "p"}
    assert pd.isna(quarterly.loc[1, "rent_index"])
    assert quarterly.loc[1, "rent_months_available"] == 1
    assert json.loads(quarterly.loc[1, "rent_flags"]) == {"2010-05": "u"}


def test_panel_merge_uses_country_and_period_and_keeps_flags() -> None:
    quarters = expected_periods(START_QUARTER, END_QUARTER, "Q")
    keys = pd.MultiIndex.from_product([COUNTRIES, quarters], names=["country", "period"]).to_frame(
        index=False
    )
    rent = keys.assign(rent_index=1.0, rent_months_available=3, rent_flags="{}")
    hpi = keys.assign(house_price_index=2.0, house_price_index_flag=None)
    gdp = keys.assign(gdp_growth=3.0, gdp_growth_flag=None)
    hpi.loc[(hpi.country == "HU") & (hpi.period == "2020-Q1"), "house_price_index"] = 9
    gdp.loc[(gdp.country == "HU") & (gdp.period == "2020-Q1"), "gdp_growth_flag"] = "p"
    result = build_panel(rent.sample(frac=1, random_state=3), hpi, gdp)
    row = result[(result.country == "HU") & (result.period == "2020-Q1")].iloc[0]
    assert row.house_price_index == 9 and row.gdp_growth_flag == "p"
    assert len(result) == 330 and not result.duplicated(["country", "period"]).any()
    with pytest.raises(DataValidationError, match="duplicate"):
        build_panel(pd.concat([rent, rent.iloc[[0]]]), hpi, gdp)


def test_quarterly_missing_and_flags_are_retained() -> None:
    spec = SourceSpec("gdp", "namq_10_gdp", "Q", {"unit": "CLV_PCH_SM"}, "2010-Q1", "2010-Q2")
    source = pd.DataFrame(
        [("HU", "2010-Q1", -3.0, "p")], columns=["country", "period", "value", "flag"]
    )
    result = process_quarterly(source, spec, "gdp_growth", ["HU"])
    assert result.loc[0, "gdp_growth"] == -3 and result.loc[0, "gdp_growth_flag"] == "p"
    assert pd.isna(result.loc[1, "gdp_growth"])
    assert result.loc[0, "source_dataset"] == "namq_10_gdp"
