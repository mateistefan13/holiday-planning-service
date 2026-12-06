"""Tool function tests using a stub client."""

import pytest

from backend.app.tools import tools as t
from backend.tests.conftest import StubClient


@pytest.fixture
def client(monkeypatch):
    stub = StubClient()
    monkeypatch.setattr(t, "_client", stub)
    return stub


def _flight_offer(price="100.00", currency="EUR", airline="AF"):
    return {
        "id": "o1",
        "itineraries": [
            {
                "segments": [
                    {
                        "carrierCode": airline,
                        "departure": {"at": "2026-12-18T08:00:00"},
                        "arrival": {"at": "2026-12-18T10:00:00"},
                    }
                ]
            }
        ],
        "price": {"total": price, "currency": currency},
    }


def test_resolve_location_empty(client):
    client.locations = []
    assert t.resolve_location("Ushuaia") == {"found": False, "keyword": "Ushuaia"}


def test_search_flights_resolves_city_and_returns_offers(client):
    client.locations = [{"subType": "CITY", "address": {"cityCode": "ROM"}, "iataCode": "FCO", "name": "ROME"}]
    client.flight_offers = [_flight_offer("250.00")]
    result = t.search_flights("Rome", "KIV", "2026-12-18", 2)
    assert result["origin"] == "ROM"
    assert result["destination"] == "KIV"
    assert result["count"] == 1
    assert result["offers"][0]["price_total"] == "250.00"
    assert client.calls[1] == ("search_flight_offers", "ROM", "KIV", "2026-12-18", 2)


def test_search_flights_unresolvable_returns_empty(client):
    client.locations = []
    result = t.search_flights("Ushuaia", "KIV", "2027-02-15", 1)
    assert result["count"] == 0
    assert "could not resolve" in result["note"]


def test_search_hotels_sorts_cheapest_first(client):
    client.locations = [{"subType": "CITY", "address": {"cityCode": "PAR"}}]
    client.hotels = [{"hotelId": "H1"}, {"hotelId": "H2"}]
    client.hotel_offers = [
        {
            "hotel": {"hotelId": "H2", "name": "Cheap"},
            "available": True,
            "offers": [{"checkInDate": "2026-12-18", "checkOutDate": "2026-12-23", "room": {"type": "STANDARD"}, "price": {"total": "50.00", "currency": "EUR"}}],
        },
        {
            "hotel": {"hotelId": "H1", "name": "Expensive"},
            "available": True,
            "offers": [{"checkInDate": "2026-12-18", "checkOutDate": "2026-12-23", "room": {"type": "STANDARD"}, "price": {"total": "300.00", "currency": "EUR"}}],
        },
    ]
    result = t.search_hotels("Paris", "2026-12-18", "2026-12-23", 2)
    assert result["offers"][0]["price_total"] == "50.00"
    assert result["offers"][0]["hotel_name"] == "Cheap"


def test_get_weather_forecast_filters_date_range(client):
    client.locations = [{"geoCode": {"latitude": 41.4, "longitude": 2.2}}]
    client.forecast = {
        "daily": {
            "time": ["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08", "2027-01-09"],
            "temperature_2m_max": [10, 11, 12, 13, 14, 15],
            "temperature_2m_min": [2, 3, 4, 5, 6, 7],
            "precipitation_sum": [0, 1, 0, 0, 0, 0],
        }
    }
    result = t.get_weather_forecast("Barcelona", "2027-01-04", "2027-01-08")
    assert result["found"] is True
    assert len(result["days"]) == 5


def test_list_calendar_events_merges_primary_and_user(monkeypatch):
    monkeypatch.setattr(t, "_user_id", lambda: "u1")
    client = StubClient()
    client.calendar_events = {
        "primary": [{"id": "1", "summary": "Busy", "start": {"date": "2026-12-10"}, "end": {"date": "2026-12-11"}}],
        "u1": [{"id": "2", "summary": "Personal", "start": {"date": "2026-12-20"}, "end": {"date": "2026-12-21"}}],
    }
    monkeypatch.setattr(t, "_client", client)
    result = t.list_calendar_events()
    assert result["count"] == 2


def test_list_calendar_events_filters_by_range(monkeypatch):
    monkeypatch.setattr(t, "_user_id", lambda: "u1")
    client = StubClient()
    client.calendar_events = {
        "primary": [{"id": "1", "summary": "Busy", "start": {"date": "2026-12-10"}, "end": {"date": "2026-12-11"}}],
    }
    monkeypatch.setattr(t, "_client", client)
    result = t.list_calendar_events(start_date="2026-12-10", end_date="2026-12-14")
    assert result["count"] == 1
    result_out = t.list_calendar_events(start_date="2026-12-20", end_date="2026-12-25")
    assert result_out["count"] == 0


def test_add_calendar_event_targets_user_calendar(monkeypatch):
    monkeypatch.setattr(t, "_user_id", lambda: "u1")
    client = StubClient()
    monkeypatch.setattr(t, "_client", client)
    result = t.add_calendar_event("Trip", "2026-12-18", "2026-12-21")
    assert result["calendar_id"] == "u1"
    assert client.inserted[0]["summary"] == "Trip"
