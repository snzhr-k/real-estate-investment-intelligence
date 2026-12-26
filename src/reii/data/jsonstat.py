"""Decode the bounded JSON-stat cube without discarding missing cells or flags."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from reii.data.catalog import COUNTRIES, SourceSpec, request_params
from reii.data.validation import DataValidationError, expected_periods, validate_observations


def _indexed(value: Any, total: int, name: str) -> dict[int, Any]:
    if isinstance(value, list):
        if len(value) > total:
            raise DataValidationError(f"{name} array exceeds cube size")
        return {i: v for i, v in enumerate(value) if v is not None}
    if not isinstance(value, dict):
        raise DataValidationError(f"Invalid JSON-stat {name}")
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.isdigit():
            raise DataValidationError(f"Invalid {name} position: {key!r}")
        position = int(key)
        if position >= total or position in result:
            raise DataValidationError(f"Out of range or duplicate {name} position: {key}")
        result[position] = item
    return result


def parse_jsonstat(payload: dict, spec: SourceSpec) -> pd.DataFrame:
    """Decode one approved cube, preserving value-less flagged cells."""
    if (
        not isinstance(payload, dict)
        or payload.get("class") != "dataset"
        or payload.get("version") != "2.0"
    ):
        raise DataValidationError("Expected a JSON-stat dataset object")
    ids, sizes, dimensions = payload.get("id"), payload.get("size"), payload.get("dimension")
    expected = {"freq", "geo", "time", *spec.filters}
    if (
        not isinstance(ids, list)
        or len(ids) != len(set(ids))
        or set(ids) != expected
        or not isinstance(sizes, list)
        or len(ids) != len(sizes)
        or not isinstance(dimensions, dict)
        or any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in sizes)
    ):
        raise DataValidationError(f"Unexpected JSON-stat dimensions for {spec.dataset}")
    categories = []
    try:
        for dim, size in zip(ids, sizes, strict=True):
            index = dimensions[dim]["category"]["index"]
            if isinstance(index, list):
                codes = index
            elif isinstance(index, dict):
                if sorted(index.values()) != list(range(size)):
                    raise DataValidationError(f"Invalid category positions for {dim}")
                codes = [code for code, _ in sorted(index.items(), key=lambda item: item[1])]
            else:
                raise DataValidationError(f"Invalid category index for {dim}")
            if len(codes) != size or len(set(codes)) != size:
                raise DataValidationError(f"Invalid category count for {dim}")
            categories.append(codes)
    except (KeyError, TypeError) as exc:
        raise DataValidationError(f"Invalid JSON-stat category: {exc}") from exc
    lookup = dict(zip(ids, categories, strict=True))
    for dim, value in {"freq": spec.frequency, **spec.filters}.items():
        if lookup[dim] != [value]:
            raise DataValidationError(
                f"Unexpected selector {dim}: {lookup[dim]!r}; expected {value}"
            )
    if not set(lookup["geo"]).issubset(COUNTRIES):
        raise DataValidationError("Unexpected source geography")
    allowed_periods = set(expected_periods(spec.start, spec.end, spec.frequency))
    if not set(lookup["time"]).issubset(allowed_periods):
        raise DataValidationError("Unexpected source time period")
    total = math.prod(sizes)
    values = _indexed(payload.get("value", {}), total, "value")
    statuses = _indexed(payload.get("status", {}), total, "status")
    for value in values.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise DataValidationError("Non-finite source observation")
    rows = []
    for position in sorted(set(values) | set(statuses)):
        n = position
        positions = []
        for size in reversed(sizes):
            positions.append(n % size)
            n //= size
        coords = {dim: categories[i][j] for i, (dim, j) in enumerate(zip(ids, reversed(positions)))}
        rows.append(
            {
                "country": coords["geo"],
                "period": coords["time"],
                "value": values.get(position),
                "flag": statuses.get(position),
            }
        )
    frame = pd.DataFrame(rows, columns=["country", "period", "value", "flag"])
    validate_observations(frame, spec.frequency, positive=spec.name != "gdp")
    return frame


def load_snapshot(snapshot: Path, spec: SourceSpec) -> tuple[pd.DataFrame, dict]:
    """Verify saved request metadata and checksum before decoding a snapshot."""
    try:
        metadata = json.loads((snapshot / f"{spec.name}.metadata.json").read_text())
        raw = (snapshot / f"{spec.name}.json").read_bytes()
        payload = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Missing or invalid snapshot for {spec.name}: {exc}") from exc
    if (
        metadata.get("status") != "downloaded"
        or metadata.get("dataset_id") != spec.dataset
        or metadata.get("parameters") != request_params(spec)
        or hashlib.sha256(raw).hexdigest() != metadata.get("sha256")
    ):
        raise DataValidationError(f"Snapshot metadata or checksum mismatch for {spec.name}")
    return parse_jsonstat(payload, spec), metadata
