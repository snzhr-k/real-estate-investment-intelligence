"""Check selector integrity and immutable request snapshots without network access."""

import json
from pathlib import Path
from typing import ClassVar

import pytest
import requests

from reii.data.catalog import SOURCES, request_params, validate_inventory
from reii.data.download import SourceDownloadError, create_snapshot, fetch_source


def test_approved_inventory_and_bounded_request() -> None:
    validate_inventory(Path("configs/sources.yaml"))
    params = request_params(SOURCES[0])
    assert params["coicop18"] == "CP0411"
    assert params["sinceTimePeriod"] == "2010-01"
    assert params["untilTimePeriod"] == "2026-06"
    assert set(params["geo"]) == {"AT", "CZ", "DE", "HU", "PL"}


def test_inventory_change_is_not_silent(tmp_path: Path) -> None:
    text = (
        Path("configs/sources.yaml")
        .read_text()
        .replace("rent_coicop18: CP0411", "rent_coicop18: TOTAL")
    )
    path = tmp_path / "sources.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="selectors differ"):
        validate_inventory(path)


def test_timeout_is_recorded_and_other_snapshots_are_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise requests.Timeout("timeout")

    monkeypatch.setattr(requests, "get", timeout)
    first, second = create_snapshot(tmp_path), create_snapshot(tmp_path)
    assert first != second
    with pytest.raises(SourceDownloadError, match="timeout"):
        fetch_source(SOURCES[0], first)
    meta = json.loads((first / "rent.metadata.json").read_text())
    assert meta["status"] == "failed"
    assert meta["dataset_id"] == "prc_hicp_minr"
    assert "geo=AT" in meta["request_url"]


def test_http_error_retains_original_response_and_failure_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailedResponse:
        content = b'{"error":"unavailable"}'
        status_code = 503
        url = "https://example.invalid/failure"
        headers: ClassVar[dict[str, str]] = {"Content-Type": "application/json"}

        def raise_for_status(self) -> None:
            raise requests.HTTPError("503 Service Unavailable")

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: FailedResponse())
    snapshot = create_snapshot(tmp_path)
    with pytest.raises(SourceDownloadError, match="503"):
        fetch_source(SOURCES[1], snapshot)
    assert (snapshot / "house_price.json").read_bytes() == FailedResponse.content
    metadata = json.loads((snapshot / "house_price.metadata.json").read_text())
    assert metadata["http_status"] == 503 and metadata["status"] == "failed"
