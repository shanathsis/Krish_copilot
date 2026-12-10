"""get_weather_forecast: live forecast from Open-Meteo (free, no API key)."""
from __future__ import annotations

from typing import Any, Callable

from .base import Tool, ToolInputError

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HttpGet = Callable[[str, dict], dict]


def _requests_get(url: str, params: dict) -> dict:
    import requests

    r = requests.get(url, params=params, timeout=8)
    r.raise_for_status()
    return r.json()


def make_weather_tool(http_get: HttpGet = _requests_get) -> Tool:
    def get_weather_forecast(location: str, days: int = 7) -> dict:
        if not location or not location.strip():
            raise ToolInputError("location is required (a town, district or state in India)")
        days = max(1, min(int(days), 16))
        geo = http_get(GEOCODE_URL, {"name": location.strip(), "count": 5,
                                     "language": "en", "format": "json", "countryCode": "IN"})
        places = geo.get("results") or []
        if not places:
            raise ToolInputError(f"Could not find '{location}' in India. Try the nearest town or "
                                 f"district name in English.")
        place = max(places, key=lambda p: p.get("population") or 0)  # prefer the larger town
        fc = http_get(FORECAST_URL, {
            "latitude": place["latitude"], "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                     "precipitation_probability_max,wind_speed_10m_max",
            "forecast_days": days, "timezone": "Asia/Kolkata"})
        d = fc["daily"]
        daily: list[dict[str, Any]] = [
            {"date": d["time"][i], "temp_max_c": d["temperature_2m_max"][i],
             "temp_min_c": d["temperature_2m_min"][i], "rain_mm": d["precipitation_sum"][i],
             "rain_chance_pct": d["precipitation_probability_max"][i],
             "wind_max_kmh": d["wind_speed_10m_max"][i]}
            for i in range(len(d["time"]))]
        rain = [x["rain_mm"] or 0 for x in daily]
        return {
            "location": ", ".join(filter(None, [place.get("name"), place.get("admin2"),
                                                place.get("admin1")])),
            "days": len(daily),
            "summary": {"total_rain_mm": round(sum(rain), 1),
                        "rainy_days": sum(1 for r in rain if r >= 2.5),  # IMD 'rainy day' threshold
                        "max_temp_c": max(x["temp_max_c"] for x in daily),
                        "min_temp_c": min(x["temp_min_c"] for x in daily)},
            "daily": daily,
            "source": "Open-Meteo forecast",
        }

    return Tool(
        name="get_weather_forecast",
        description=("Get the live weather forecast (rain, temperature, wind) for up to 16 days "
                     "for a town or district in India. Use for sowing, spraying, irrigation or "
                     "harvest timing questions. Pass the place name in English."),
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "Town/district/state in English, e.g. Warangal"},
                "days": {"type": "integer", "minimum": 1, "maximum": 16, "description": "Default 7"},
            },
            "required": ["location"],
        },
        fn=get_weather_forecast,
    )
