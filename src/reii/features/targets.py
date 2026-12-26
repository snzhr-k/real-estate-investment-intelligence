"""Candidate labels only; no real-time feature availability is asserted."""

import numpy as np
import pandas as pd

from reii.data.validation import DataValidationError, validate_observations


def make_forward_rent_target(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute four-quarter log rent growth using exact country/period endpoints.

    This returns labels and keys only. A future rent index never becomes a feature.
    Missing or out-of-sample endpoints remain null; flags remain in the source panel.
    This computation does not establish when an input was historically available.
    """
    required = {"country", "period", "rent_index"}
    if not required.issubset(panel.columns):
        raise DataValidationError("Panel lacks target inputs")
    source = panel[["country", "period", "rent_index"]].copy()
    validate_observations(
        source.rename(columns={"rent_index": "value"}).assign(flag=None), "Q", positive=True
    )
    source["rent_index"] = pd.to_numeric(source["rent_index"], errors="raise").astype(float)
    future = source.copy()
    future["period"] = future["period"].map(lambda value: str(pd.Period(value, freq="Q") - 4))
    future["period"] = future["period"].str.replace("Q", "-Q", regex=False)
    future = future.rename(columns={"rent_index": "future_rent"})
    merged = source.merge(future, on=["country", "period"], how="left", validate="one_to_one")
    target = 100 * (np.log(merged["future_rent"]) - np.log(merged["rent_index"]))
    return merged[["country", "period"]].assign(target_rent_growth_4q=target)
