import pytest

from krishi.tools.base import Tool, ToolInputError, TurnContext
from krishi.tools.agripredict import season_from_month
from krishi.tools.weather import make_weather_tool


# ---------------------------------------------------------------- base
def test_tool_errors_become_results_not_exceptions():
    def fn(x: int):
        raise ToolInputError("x must be even")

    t = Tool("t", "d", {"type": "object"}, fn)
    assert t.run({"x": 1}, TurnContext()) == {"error": "x must be even"}
    assert "Invalid arguments" in t.run({"y": 1}, TurnContext())["error"]
    assert "not valid JSON" in t.run({"_unparsed": "{bad"}, TurnContext())["error"]


def test_turn_context_numbers_sources_once():
    ctx = TurnContext()
    assert ctx.register_source("a", "f.pdf", 1, "t") == "S1"
    assert ctx.register_source("b", "f.pdf", 2, "t") == "S2"
    assert ctx.register_source("a", "f.pdf", 1, "t") == "S1"


# ---------------------------------------------------------------- weather
def fake_http(url, params):
    if "geocoding" in url:
        if params["name"] == "Nowhere":
            return {}
        return {"results": [
            {"name": "Warangal", "admin2": "Warangal", "admin1": "Telangana",
             "latitude": 17.97, "longitude": 79.6, "population": 700000},
            {"name": "Warangal", "admin1": "Elsewhere", "latitude": 1, "longitude": 1, "population": 10}]}
    assert params["latitude"] == 17.97          # picked the bigger town
    return {"daily": {"time": ["2026-12-09", "2026-12-10", "2026-12-11"],
                      "temperature_2m_max": [30, 31, 29], "temperature_2m_min": [18, 19, 17],
                      "precipitation_sum": [0, 12.4, 3.0],
                      "precipitation_probability_max": [5, 80, 40],
                      "wind_speed_10m_max": [10, 22, 15]}}


def test_weather_summary():
    out = make_weather_tool(fake_http).run({"location": "Warangal", "days": 3}, TurnContext())
    assert out["location"] == "Warangal, Warangal, Telangana"
    assert out["summary"] == {"total_rain_mm": 15.4, "rainy_days": 2, "max_temp_c": 31, "min_temp_c": 17}


def test_weather_unknown_place():
    out = make_weather_tool(fake_http).run({"location": "Nowhere"}, TurnContext())
    assert "Could not find" in out["error"]


# ---------------------------------------------------------------- agripredict
@pytest.mark.parametrize("month,season", [(7, "Kharif"), (12, "Rabi"), (2, "Rabi"), (4, "Summer")])
def test_season_rule_matches_agripredict(month, season):
    assert season_from_month(month) == season


def test_yield_resolves_aliases_and_case(agripredict):
    out = agripredict.predict_yield("paddy", "TELANGANA", "kharif", farm_area_hectares=2)
    assert out["crop"] == "Rice" and out["season"] == "Kharif"
    assert 0.5 < out["predicted_yield_tonnes_per_hectare"] < 10
    assert out["estimated_production_tonnes"] == pytest.approx(
        out["predicted_yield_tonnes_per_hectare"] * 2, abs=0.01)


def test_yield_rejects_unknown_crop_with_options(agripredict):
    with pytest.raises(ToolInputError, match="Valid options"):
        agripredict.predict_yield("dragonfruit", "Telangana", "Kharif")


def test_yield_state_alias(agripredict):
    assert agripredict.predict_yield("Rice", "Orissa", "Kharif")["state"] == "Odisha"


def test_yield_warns_on_unseen_combination(agripredict):
    out = agripredict.predict_yield("Coconut", "Punjab", "Rabi")
    assert out["warnings"]


def test_price_basic_and_month_name(agripredict):
    a = agripredict.predict_price("Groundnut", "andhra pradesh", "October")
    b = agripredict.predict_price("groundnut", "Andhra Pradesh", 10)
    assert a["predicted_modal_price_rs_per_quintal"] == b["predicted_modal_price_rs_per_quintal"] > 0
    assert a["season"] == "Kharif" and "not a live price" in a["caveat"]


def test_price_rejects_unsupported_crop(agripredict):
    with pytest.raises(ToolInputError, match="price model supports only"):
        agripredict.predict_price("Wheat", "Punjab", 4)


def test_price_falls_back_to_global_model_for_weak_crop(agripredict):
    # jowar's crop-specific model has R2 below 0.5, so the global model is used
    out = agripredict.predict_price("jowar", "Karnataka", 1)
    assert out["model"]["used"].startswith("global")


def test_tool_schemas_are_valid(agripredict):
    for t in agripredict.tools():
        s = t.schema()
        assert s["type"] == "function" and s["function"]["parameters"]["required"]
