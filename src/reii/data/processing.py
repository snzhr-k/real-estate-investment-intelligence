"""Convert source observations to a documented country-quarter panel."""

import json
from collections.abc import Sequence

import pandas as pd

from reii.data.catalog import COUNTRIES, END_QUARTER, START_QUARTER, SourceSpec
from reii.data.validation import (
    DataValidationError,
    complete_grid,
    expected_periods,
    validate_observations,
)


def _with_provenance(frame: pd.DataFrame, spec: SourceSpec) -> pd.DataFrame:
    result = frame.copy()
    result["source_dataset"] = spec.dataset
    result["unit"] = spec.filters["unit"]
    result["frequency"] = spec.frequency
    return result


def process_rents(
    frame: pd.DataFrame, spec: SourceSpec, countries: Sequence[str] = COUNTRIES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build monthly and quarterly rent data; never average an incomplete quarter."""
    validate_observations(frame, "M", positive=True)
    monthly = complete_grid(frame, countries, expected_periods(spec.start, spec.end, "M"))
    monthly["quarter"] = monthly["period"].map(
        lambda period: f"{period[:4]}-Q{(int(period[5:]) - 1) // 3 + 1}"
    )
    records = []
    for (country, quarter), group in monthly.groupby(["country", "quarter"], sort=True):
        count = int(group["value"].notna().sum())
        flags = {
            period: flag
            for period, flag in group[["period", "flag"]].itertuples(index=False, name=None)
            if pd.notna(flag)
        }
        records.append(
            {
                "country": country,
                "period": quarter,
                "rent_index": float(group["value"].mean()) if count == 3 else None,
                "rent_months_available": count,
                "rent_flags": json.dumps(flags, sort_keys=True),
            }
        )
    quarterly = pd.DataFrame(records)
    quarterly["source_dataset"] = spec.dataset
    quarterly["unit"] = spec.filters["unit"]
    quarterly["frequency"] = "Q"
    return _with_provenance(monthly, spec), quarterly


def process_quarterly(
    frame: pd.DataFrame, spec: SourceSpec, column: str, countries: Sequence[str] = COUNTRIES
) -> pd.DataFrame:
    """Standardize a quarterly indicator and retain its original status flag."""
    validate_observations(frame, "Q", positive=spec.name != "gdp")
    full = complete_grid(frame, countries, expected_periods(spec.start, spec.end, "Q"))
    full = full.rename(columns={"value": column, "flag": f"{column}_flag"})
    return _with_provenance(full, spec)


def build_panel(rent: pd.DataFrame, house_price: pd.DataFrame, gdp: pd.DataFrame) -> pd.DataFrame:
    """Merge standardized indicators on stable country codes and quarter identifiers."""
    keys = ["country", "period"]
    selections = (
        (rent, keys + ["rent_index", "rent_months_available", "rent_flags"]),
        (house_price, keys + ["house_price_index", "house_price_index_flag"]),
        (gdp, keys + ["gdp_growth", "gdp_growth_flag"]),
    )
    for data, columns in selections:
        if not set(columns).issubset(data.columns) or data.duplicated(keys).any():
            raise DataValidationError("Invalid or duplicate keys in processed indicator")
    merged = selections[0][0][selections[0][1]]
    for data, columns in selections[1:]:
        merged = merged.merge(data[columns], on=keys, how="outer", validate="one_to_one")
    merged = merged.sort_values(keys).reset_index(drop=True)
    if merged.duplicated(keys).any():
        raise DataValidationError("Duplicate panel keys")
    # Re-validate each output column; missing observations are allowed and reported.
    for column, flag, positive in (
        ("rent_index", "rent_flags", True),
        ("house_price_index", "house_price_index_flag", True),
        ("gdp_growth", "gdp_growth_flag", False),
    ):
        check = merged[keys + [column, flag]].rename(columns={column: "value", flag: "flag"})
        validate_observations(check, "Q", positive=positive)
    expected = complete_grid(
        merged[keys], COUNTRIES, expected_periods(START_QUARTER, END_QUARTER, "Q")
    )
    if set(map(tuple, merged[keys].to_numpy())) != set(map(tuple, expected[keys].to_numpy())):
        raise DataValidationError("Panel country-quarter grid is not the approved scope")
    return merged
