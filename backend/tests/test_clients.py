"""Mock API client tests: failover, retry, and error handling."""

import httpx
import pytest

from backend.app.config.settings import Settings
from backend.app.tools.tools import MockApiClient, ToolError


def _settings():
    return Settings(
        _env_file=None,
        mock_api_base_url="http://primary",
        mock_api_fallback_url="http://fallback",
        max_retries=2,
        request_timeout_seconds=1,
    )


class FakeResponse:
    def __init__(self, status_code, json_data=None, text=""):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.text = text

    def json(self):
        return self._json


class FakeTransport:
    def __init__(self, handler):
        self._handler = handler

    def request(self, method, url, params=None, json=None, headers=None):
        return self._handler(method, url, params=params, json=json, headers=headers)


def test_success_on_primary():
    client = MockApiClient(_settings())
    calls = []

    def handler(method, url, **kwargs):
        calls.append(url)
        return FakeResponse(200, {"data": [{"iataCode": "ROM"}]})

    client._client = FakeTransport(handler)
    assert client.search_locations("Rome") == [{"iataCode": "ROM"}]
    assert calls == ["http://primary/reference-data/locations"]


def test_failover_when_primary_down():
    client = MockApiClient(_settings())
    calls = []

    def handler(method, url, **kwargs):
        calls.append(url)
        if url.startswith("http://primary"):
            raise httpx.ConnectError("down")
        return FakeResponse(200, {"data": [{"iataCode": "ROM"}]})

    client._client = FakeTransport(handler)
    assert client.search_locations("Rome") == [{"iataCode": "ROM"}]
    assert "http://fallback/reference-data/locations" in calls


def test_retry_on_500_then_success():
    client = MockApiClient(_settings())
    attempts = []

    def handler(method, url, **kwargs):
        attempts.append(url)
        if len(attempts) < 2:
            return FakeResponse(500)
        return FakeResponse(200, {"data": []})

    client._client = FakeTransport(handler)
    assert client.search_locations("X") == []
    assert len(attempts) == 2


def test_raises_on_4xx():
    client = MockApiClient(_settings())

    def handler(method, url, **kwargs):
        return FakeResponse(400, text="bad request")

    client._client = FakeTransport(handler)
    with pytest.raises(ToolError):
        client.search_locations("X")


def test_raises_after_exhausted_retries():
    client = MockApiClient(_settings())

    def handler(method, url, **kwargs):
        return FakeResponse(503)

    client._client = FakeTransport(handler)
    with pytest.raises(ToolError):
        client.search_locations("X")


def test_calendar_requests_send_bearer():
    client = MockApiClient(_settings())
    seen_headers = []

    def handler(method, url, params=None, json=None, headers=None):
        seen_headers.append(headers)
        return FakeResponse(200, {"items": []})

    client._client = FakeTransport(handler)
    client.list_events("primary")
    assert seen_headers[0]["Authorization"] == "Bearer mock-token"
