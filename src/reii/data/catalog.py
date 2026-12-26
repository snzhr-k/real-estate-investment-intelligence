"""Approved dataset selectors and the fixed Phase 2 pilot scope."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

COUNTRIES = ("AT", "CZ", "DE", "HU", "PL")
START_QUARTER = "2010-Q1"
END_QUARTER = "2026-Q2"


@dataclass(frozen=True)
class SourceSpec:
    """One official dataset and its exact approved selection."""

    name: str
    dataset: str
    frequency: str
    filters: dict[str, str]
    start: str
    end: str


SOURCES = (
    SourceSpec(
        "rent",
        "prc_hicp_minr",
        "M",
        {"unit": "I25", "coicop18": "CP0411"},
        "2010-01",
        "2026-06",
    ),
    SourceSpec(
        "house_price",
        "prc_hpi_q",
        "Q",
        {"unit": "I25_Q", "purchase": "TOTAL"},
        START_QUARTER,
        END_QUARTER,
    ),
    SourceSpec(
        "gdp",
        "namq_10_gdp",
        "Q",
        {"unit": "CLV_PCH_SM", "na_item": "B1GQ", "s_adj": "SCA"},
        START_QUARTER,
        END_QUARTER,
    ),
)


def validate_inventory(path: Path) -> None:
    """Fail closed if the approved inventory no longer agrees with the pilot."""
    with path.open(encoding="utf-8") as handle:
        inventory: Any = yaml.safe_load(handle)
    try:
        entries = inventory["sources"]["eurostat"]["datasets"]
        for spec in SOURCES:
            matching = [item for item in entries if item["id"] == spec.dataset]
            if len(matching) != 1:
                raise ValueError(f"Expected one inventory entry for {spec.dataset}")
            filters = matching[0]["filters"]
            approved = {"freq": filters["frequency"], "unit": filters["unit"]}
            if spec.name == "rent":
                approved["coicop18"] = filters["rent_coicop18"]
            elif spec.name == "house_price":
                approved["purchase"] = filters["purchase"]
            else:
                approved.update(na_item=filters["na_item"], s_adj=filters["seasonal_adjustment"])
            if approved != {"freq": spec.frequency, **spec.filters}:
                raise ValueError(f"Approved selectors differ for {spec.dataset}: {approved}")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid source inventory: {exc}") from exc


def request_params(spec: SourceSpec) -> dict[str, str | list[str]]:
    """Return the constrained Eurostat statistics API query parameters."""
    return {
        "lang": "en",
        "freq": spec.frequency,
        **spec.filters,
        "geo": list(COUNTRIES),
        "sinceTimePeriod": spec.start,
        "untilTimePeriod": spec.end,
    }
