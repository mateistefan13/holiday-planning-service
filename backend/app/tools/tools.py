"""Live-data tools for the agent, plus the HTTP client for the mock APIs.

Tool names intentionally contain a domain keyword
(flight/hotel/weather/forecast/calendar/location) so external evaluators can
identify each tool from the call trace.
"""

from __future__ import annotations

import contextvars
import time

import httpx

from backend.app.config.settings import Settings, get_settings


class ToolError(RuntimeError):
    pass


class MockApiClient:
    def __init__(self, settings: Settings):
        self._base_urls = [settings.mock_api_base_url, settings.mock_api_fallback_url]
        self._timeout = settings.request_timeout_seconds
        self._max_retries = settings.max_retries
        self._bearer = settings.calendar_bearer_token
        self._client = httpx.Client(timeout=self._timeout)

    def _request(self, method, path, *, params=None, json=None, bearer=False) -> dict:
        headers = {}
        if bearer:
            headers["Authorization"] = f"Bearer {self._bearer}"

        last_error = ToolError("request failed")
        for base in self._base_urls:
            url = base.rstrip("/") + path
            for attempt in range(self._max_retries):
                try:
                    resp = self._client.request(
                        method, url, params=params, json=json, headers=headers
                    )
                except httpx.HTTPError as exc:
                    last_error = ToolError(f"network error: {exc}")
                    time.sleep(0.3 * (attempt + 1))
                    continue
                if 200 <= resp.status_code < 300:
                    try:
                        return resp.json()
                    except ValueError:
                        return {}
                if resp.status_code < 500:
                    raise ToolError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                last_error = ToolError(f"HTTP {resp.status_code}")
                time.sleep(0.3 * (attempt + 1))
        raise last_error

    def search_locations(self, keyword: str) -> list[dict]:
        data = self._request(
            "GET", "/reference-data/locations", params={"keyword": keyword}
        )
        return data.get("data", [])

    def list_hotels_by_city(self, city_code: str) -> list[dict]:
        data = self._request(
            "GET",
            "/reference-data/locations/hotels/by-city",
            params={"cityCode": city_code},
        )
        return data.get("data", [])

    def get_hotel_offers(
        self, hotel_ids: list[str], check_in: str, check_out: str, adults: int
    ) -> list[dict]:
        data = self._request(
            "GET",
            "/shopping/hotel-offers",
            params={
                "hotelIds": ",".join(hotel_ids),
                "checkInDate": check_in,
                "checkOutDate": check_out,
                "adults": adults,
            },
        )
        return data.get("data", [])

    def search_flight_offers(
        self, origin: str, destination: str, date: str, adults: int
    ) -> list[dict]:
        data = self._request(
            "GET",
            "/shopping/flight-offers",
            params={
                "originLocationCode": origin,
                "destinationLocationCode": destination,
                "departureDate": date,
                "adults": adults,
            },
        )
        return data.get("data", [])

    def get_forecast(self, latitude: float, longitude: float, start_date: str) -> dict:
        return self._request(
            "GET",
            "/v1/forecast",
            params={"latitude": latitude, "longitude": longitude, "start_date": start_date},
        )

    def list_events(self, calendar_id: str) -> list[dict]:
        data = self._request(
            "GET",
            f"/calendar/v3/calendars/{calendar_id}/events",
            bearer=True,
        )
        return data.get("items", [])

    def insert_event(
        self, calendar_id: str, summary: str, start_date: str, end_date: str
    ) -> dict:
        return self._request(
            "POST",
            f"/calendar/v3/calendars/{calendar_id}/events",
            json={
                "summary": summary,
                "start": {"date": start_date},
                "end": {"date": end_date},
            },
            bearer=True,
        )


_client: MockApiClient | None = None
_request_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "request_ctx", default={}
)


def get_client() -> MockApiClient:
    global _client
    if _client is None:
        _client = MockApiClient(get_settings())
    return _client


def set_client(client: MockApiClient) -> None:
    global _client
    _client = client


def set_user_id(user_id: str) -> None:
    _request_ctx.set({"user_id": user_id})


def _user_id() -> str:
    return _request_ctx.get().get("user_id", "unknown")


def _is_code(value: str) -> bool:
    value = (value or "").strip().upper()
    return len(value) == 3 and value.isalpha()


def _resolve_city_code(keyword: str) -> str | None:
    locations = get_client().search_locations(keyword)
    for loc in locations:
        code = (loc.get("address") or {}).get("cityCode")
        if loc.get("subType") == "CITY" and code:
            return code
    for loc in locations:
        code = (loc.get("address") or {}).get("cityCode")
        if code:
            return code
    if _is_code(keyword):
        return keyword.strip().upper()
    return None


def _resolve_geo(keyword: str) -> tuple[float, float] | None:
    locations = get_client().search_locations(keyword)
    for loc in locations:
        geo = loc.get("geoCode") or {}
        if geo.get("latitude") is not None and geo.get("longitude") is not None:
            return float(geo["latitude"]), float(geo["longitude"])
    return None


def resolve_location(keyword: str) -> dict:
    """Resolve a city name or airport code to its IATA city code and coordinates."""
    locations = get_client().search_locations(keyword)
    if not locations:
        return {"found": False, "keyword": keyword}
    loc = locations[0]
    code = (loc.get("address") or {}).get("cityCode")
    if not code:
        for item in locations:
            candidate = (item.get("address") or {}).get("cityCode")
            if candidate:
                loc = item
                code = candidate
                break
    geo = loc.get("geoCode") or {}
    return {
        "found": True,
        "keyword": keyword,
        "iata_code": loc.get("iataCode"),
        "city_code": code,
        "name": loc.get("name"),
        "sub_type": loc.get("subType"),
        "latitude": geo.get("latitude"),
        "longitude": geo.get("longitude"),
    }


def search_flights(
    origin: str, destination: str, departure_date: str, adults: int = 1
) -> dict:
    """Search one-way flight offers. Each offer is a single one-way leg."""
    origin_code = origin if _is_code(origin) else _resolve_city_code(origin)
    destination_code = (
        destination if _is_code(destination) else _resolve_city_code(destination)
    )
    if not origin_code or not destination_code:
        return {"offers": [], "count": 0, "note": "could not resolve origin or destination"}

    offers = get_client().search_flight_offers(
        origin_code, destination_code, departure_date, adults
    )
    compact = []
    for offer in offers:
        itinerary = (offer.get("itineraries") or [{}])[0]
        segments = itinerary.get("segments") or []
        first = segments[0] if segments else {}
        last = segments[-1] if segments else {}
        compact.append(
            {
                "id": offer.get("id"),
                "airline": first.get("carrierCode"),
                "departure": (first.get("departure") or {}).get("at"),
                "arrival": (last.get("arrival") or {}).get("at"),
                "stops": len(segments) - 1 if segments else 0,
                "price_total": (offer.get("price") or {}).get("total"),
                "currency": (offer.get("price") or {}).get("currency"),
            }
        )
    return {
        "origin": origin_code,
        "destination": destination_code,
        "date": departure_date,
        "adults": adults,
        "count": len(compact),
        "offers": compact,
    }


def search_hotels(
    city: str, check_in: str, check_out: str, adults: int = 1
) -> dict:
    """Search hotel offers for a city and date range, cheapest first."""
    city_code = city if _is_code(city) else _resolve_city_code(city)
    if not city_code:
        return {"offers": [], "count": 0, "note": "could not resolve city"}

    hotels = get_client().list_hotels_by_city(city_code)
    hotel_ids = [h["hotelId"] for h in hotels if h.get("hotelId")][:5]
    if not hotel_ids:
        return {"city_code": city_code, "offers": [], "count": 0, "note": "no hotels found"}

    hotel_offers = get_client().get_hotel_offers(
        hotel_ids, check_in, check_out, adults
    )
    compact = []
    for ho in hotel_offers:
        hotel = ho.get("hotel") or {}
        for offer in ho.get("offers") or []:
            price = offer.get("price") or {}
            room = offer.get("room") or {}
            compact.append(
                {
                    "hotel_id": hotel.get("hotelId"),
                    "hotel_name": hotel.get("name"),
                    "room_type": room.get("type"),
                    "check_in": offer.get("checkInDate"),
                    "check_out": offer.get("checkOutDate"),
                    "price_total": price.get("total"),
                    "currency": price.get("currency"),
                    "available": bool(ho.get("available")),
                }
            )
    compact.sort(key=lambda o: float(o["price_total"] or "0"))
    return {
        "city_code": city_code,
        "check_in": check_in,
        "check_out": check_out,
        "adults": adults,
        "count": len(compact),
        "offers": compact,
    }


def get_weather_forecast(location: str, start_date: str, end_date: str) -> dict:
    """Get a daily weather forecast for a location over a date range."""
    geo = _resolve_geo(location)
    if not geo:
        return {"found": False, "location": location}
    forecast = get_client().get_forecast(geo[0], geo[1], start_date)
    daily = forecast.get("daily") or {}
    times = daily.get("time", [])
    temps_max = daily.get("temperature_2m_max", [])
    temps_min = daily.get("temperature_2m_min", [])
    precip = daily.get("precipitation_sum", [])

    days = []
    for i, day in enumerate(times):
        if start_date <= day <= end_date:
            days.append(
                {
                    "date": day,
                    "temp_max_c": temps_max[i] if i < len(temps_max) else None,
                    "temp_min_c": temps_min[i] if i < len(temps_min) else None,
                    "precipitation_mm": precip[i] if i < len(precip) else None,
                }
            )
    return {"location": location, "found": True, "days": days}


def _event_overlaps(event: dict, start_date: str, end_date: str) -> bool:
    ev_start = (event.get("start") or {}).get("date") or (event.get("start") or {}).get(
        "dateTime", ""
    )[:10]
    ev_end = (event.get("end") or {}).get("date") or (event.get("end") or {}).get(
        "dateTime", ""
    )[:10]
    if not start_date or not end_date:
        return True
    if ev_start and ev_end:
        return ev_start <= end_date and ev_end >= start_date
    return bool(ev_start) and start_date <= ev_start <= end_date


def list_calendar_events(start_date: str = "", end_date: str = "") -> dict:
    """List the user's calendar events, optionally within a date range."""
    user_id = _user_id()
    events = []
    for calendar_id in ("primary", user_id):
        try:
            events += get_client().list_events(calendar_id)
        except ToolError as exc:
            events += [{"calendar_id": calendar_id, "error": str(exc)}]

    filtered = [
        e for e in events if _event_overlaps(e, start_date, end_date)
    ] if (start_date and end_date) else events

    compact = []
    for e in filtered:
        start = (e.get("start") or {}).get("date") or (e.get("start") or {}).get(
            "dateTime", ""
        )
        compact.append({"summary": e.get("summary"), "start": start, "id": e.get("id")})
    return {"calendars": ["primary", user_id], "events": compact, "count": len(compact)}


def add_calendar_event(summary: str, start_date: str, end_date: str) -> dict:
    """Add an all-day event to the user's calendar. Requires prior approval."""
    user_id = _user_id()
    event = get_client().insert_event(user_id, summary, start_date, end_date)
    return {"created": True, "calendar_id": user_id, "event_id": event.get("id"), "summary": summary}


def list_preferences() -> dict:
    """Read the user's stored long-term preferences."""
    from backend.app.agent.graph import get_preference_store

    prefs = get_preference_store().get(_user_id())
    return {"preferences": prefs}


def save_preferences(preferences: list[str]) -> dict:
    """Store long-term preferences, only after explicit user confirmation."""
    from backend.app.agent.graph import get_preference_store

    updated = get_preference_store().save(_user_id(), preferences)
    return {"preferences": updated}


def delete_preferences() -> dict:
    """Delete all stored long-term preferences."""
    from backend.app.agent.graph import get_preference_store

    get_preference_store().clear(_user_id())
    return {"preferences": []}


def search_guide(query: str, destination: str = "") -> dict:
    """Retrieve static guide info from the Wikivoyage corpus, filtered by destination."""
    from backend.app.rag.rag import retrieve

    return retrieve(query, destination)
