"""Download immutable, narrowly filtered Eurostat response snapshots."""

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import requests

from reii.data.catalog import SOURCES, SourceSpec, request_params

LOGGER = logging.getLogger(__name__)
API_ROOT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"


class SourceDownloadError(RuntimeError):
    """A source request failed or returned an invalid response."""


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def create_snapshot(raw_dir: Path) -> Path:
    """Create a new run directory without overwriting prior extractions."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    snapshot = raw_dir / name
    snapshot.mkdir()
    return snapshot


def fetch_source(spec: SourceSpec, snapshot: Path) -> None:
    """Save the original response and request metadata, including on HTTP errors."""
    params = request_params(spec)
    url = f"{API_ROOT}/{spec.dataset}"
    prepared = requests.Request("GET", url, params=params).prepare()
    metadata = {
        "dataset_id": spec.dataset,
        "indicator": spec.name,
        "request_url": prepared.url,
        "parameters": params,
        "requested_at_utc": datetime.now(UTC).isoformat(),
        "timeout_seconds": {"connect": 10, "read": 60},
    }
    response_file = snapshot / f"{spec.name}.json"
    metadata_file = snapshot / f"{spec.name}.metadata.json"
    LOGGER.info("Requesting %s", spec.dataset)
    try:
        response = requests.get(url, params=params, timeout=(10, 60))
        with response_file.open("xb") as handle:
            handle.write(response.content)
        metadata.update(
            final_url=response.url,
            extracted_at_utc=datetime.now(UTC).isoformat(),
            http_status=response.status_code,
            content_type=response.headers.get("Content-Type"),
            sha256=hashlib.sha256(response.content).hexdigest(),
            byte_count=len(response.content),
        )
        response.raise_for_status()
        if "json" not in response.headers.get("Content-Type", "").lower():
            raise SourceDownloadError("Unexpected content type; expected JSON")
        try:
            payload = response.json()
        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            raise SourceDownloadError("Response was not valid JSON") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("class") != "dataset"
            or payload.get("version") != "2.0"
        ):
            raise SourceDownloadError("Response was not a JSON-stat dataset")
        metadata["source_updated"] = payload.get("updated")
        metadata["status"] = "downloaded"
    except (requests.RequestException, SourceDownloadError) as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        _write_json(metadata_file, metadata)
        raise SourceDownloadError(f"{spec.dataset}: {exc}; snapshot: {snapshot}") from exc
    _write_json(metadata_file, metadata)


def load_rents(snapshot: Path) -> None:
    """Download the approved monthly paid-rent series."""
    fetch_source(SOURCES[0], snapshot)


def load_house_prices(snapshot: Path) -> None:
    """Download the approved quarterly house-price series."""
    fetch_source(SOURCES[1], snapshot)


def load_gdp_growth(snapshot: Path) -> None:
    """Download the approved quarterly real GDP growth series."""
    fetch_source(SOURCES[2], snapshot)


def download_all(raw_dir: Path) -> Path:
    """Fetch three sources once each, retaining partial snapshots on failure."""
    snapshot = create_snapshot(raw_dir)
    for loader in (load_rents, load_house_prices, load_gdp_growth):
        loader(snapshot)
    return snapshot
