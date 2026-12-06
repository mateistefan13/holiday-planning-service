"""Shared test fixtures and lightweight stubs."""

from __future__ import annotations

from langchain_core.messages import AIMessage


class StubClient:
    def __init__(self):
        self.locations: list[dict] = []
        self.hotels: list[dict] = []
        self.hotel_offers: list[dict] = []
        self.flight_offers: list[dict] = []
        self.forecast: dict = {}
        self.calendar_events: dict[str, list[dict]] = {}
        self.inserted: list[dict] = []
        self.calls: list[tuple] = []

    def search_locations(self, keyword):
        self.calls.append(("search_locations", keyword))
        return self.locations

    def list_hotels_by_city(self, city_code):
        self.calls.append(("list_hotels_by_city", city_code))
        return self.hotels

    def get_hotel_offers(self, hotel_ids, check_in, check_out, adults):
        self.calls.append(("get_hotel_offers", hotel_ids, check_in, check_out, adults))
        return self.hotel_offers

    def search_flight_offers(self, origin, destination, date, adults):
        self.calls.append(("search_flight_offers", origin, destination, date, adults))
        return self.flight_offers

    def get_forecast(self, latitude, longitude, start_date):
        self.calls.append(("get_forecast", latitude, longitude, start_date))
        return self.forecast

    def list_events(self, calendar_id):
        self.calls.append(("list_events", calendar_id))
        return self.calendar_events.get(calendar_id, [])

    def insert_event(self, calendar_id, summary, start_date, end_date):
        self.calls.append(("insert_event", calendar_id, summary, start_date, end_date))
        self.inserted.append({"calendar_id": calendar_id, "summary": summary})
        return {"id": "evt1", "summary": summary}


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None, **kwargs):
        return self.responses.pop(0)


def ai_tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


def ai_text(content: str) -> AIMessage:
    return AIMessage(content=content)
