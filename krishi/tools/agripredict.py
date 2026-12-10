"""Crop yield and market price prediction tools, backed by the AgriPredict AI models.

Fixes three problems in the original AgriPredict Flask app:
 1. Unknown crop/state names were silently encoded as 0 (= a different crop).
    Here they are resolved through aliases + fuzzy matching, or rejected with
    the list of valid options so the LLM can correct itself.
 2. Train/serve skew: the yield model was trained on seasonal climate averages
    and state-level fertiliser totals, but the app fed it a 7-day forecast and
    a fixed default. Here the model gets the same kind of values it was trained on.
 3. The model's "Area" feature is a state's total crop area. A farmer's plot
    (1-5 ha) is far outside that range, so the farmer's area only scales the
    production estimate; it is not fed to the model.
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

from .base import Tool, ToolInputError

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june",
                                      "july", "august", "september", "october",
                                      "november", "december"], start=1)}

# Common English / regional names -> names used in the training data.
CROP_ALIASES = {
    "paddy": "Rice", "rice": "Rice", "wheat": "Wheat", "corn": "Maize", "maize": "Maize",
    "sorghum": "Jowar", "jowar": "Jowar", "pearl millet": "Bajra", "bajra": "Bajra",
    "finger millet": "Ragi", "ragi": "Ragi", "red gram": "Arhar/Tur", "redgram": "Arhar/Tur",
    "pigeon pea": "Arhar/Tur", "pigeonpea": "Arhar/Tur", "tur": "Arhar/Tur", "arhar": "Arhar/Tur",
    "toor": "Arhar/Tur", "green gram": "Moong(Green Gram)", "greengram": "Moong(Green Gram)",
    "moong": "Moong(Green Gram)", "mung": "Moong(Green Gram)", "black gram": "Urad",
    "blackgram": "Urad", "urad": "Urad", "chickpea": "Gram", "bengal gram": "Gram",
    "chana": "Gram", "groundnut": "Groundnut", "peanut": "Groundnut", "cotton": "Cotton(lint)",
    "chilli": "Dry chillies", "chillies": "Dry chillies", "red chilli": "Dry chillies",
    "mustard": "Rapeseed &Mustard", "rapeseed": "Rapeseed &Mustard", "soybean": "Soyabean",
    "soya": "Soyabean", "sesame": "Sesamum", "til": "Sesamum", "lentil": "Masoor",
    "horse gram": "Horse-gram", "cowpea": "Cowpea(Lobia)", "sugar cane": "Sugarcane",
}
PRICE_ALIASES = {
    "paddy": "rice", "corn": "maize", "sorghum": "jowar", "pearl millet": "bajra",
    "peanut": "groundnut", "green gram": "moong", "greengram": "moong", "mung": "moong",
    "moong(green gram)": "moong", "black gram": "urad", "blackgram": "urad",
}
STATE_ALIASES = {
    "chhattisgarh": ["chhattisgarh", "chattisgarh"], "delhi": ["delhi", "nct of delhi"],
    "puducherry": ["puducherry", "pondicherry"], "odisha": ["odisha", "orissa"],
    "telangana": ["telangana"], "andhra pradesh": ["andhra pradesh", "ap"],
    "jammu and kashmir": ["jammu and kashmir", "j&k"], "uttarakhand": ["uttarakhand", "uttaranchal"],
}


def _norm(s: str) -> str:
    return " ".join(str(s).lower().replace("_", " ").split())


def _resolve(value: str, options: list[str], kind: str, aliases: dict[str, str] | None = None) -> str:
    """Exact (case-insensitive) -> alias -> fuzzy match -> error listing valid options."""
    if not value or not str(value).strip():
        raise ToolInputError(f"{kind} is required")
    v = _norm(value)
    by_norm = {_norm(o): o for o in options}
    if v in by_norm:
        return by_norm[v]
    if aliases and v in aliases and _norm(aliases[v]) in by_norm:
        return by_norm[_norm(aliases[v])]
    for canonical, names in STATE_ALIASES.items():
        if v in names:
            for n in names:
                if n in by_norm:
                    return by_norm[n]
    close = difflib.get_close_matches(v, list(by_norm), n=1, cutoff=0.85)
    if close:
        return by_norm[close[0]]
    raise ToolInputError(f"Unknown {kind} '{value}'. Valid options: {', '.join(sorted(options))}")


def season_from_month(month: int) -> str:
    if month in (6, 7, 8, 9, 10):
        return "Kharif"
    if month in (11, 12, 1, 2, 3):
        return "Rabi"
    return "Summer"


def _month(value) -> int:
    if isinstance(value, (int, float)) and 1 <= int(value) <= 12:
        return int(value)
    m = MONTHS.get(_norm(value)) if isinstance(value, str) else None
    if m is None and isinstance(value, str) and value.strip().isdigit():
        m = int(value) if 1 <= int(value) <= 12 else None
    if m is None:
        raise ToolInputError(f"month must be 1-12 or a month name, got '{value}'")
    return m


class AgriPredict:
    def __init__(self, bundle: dict):
        self.y = bundle["yield"]
        self.p = bundle["price"]
        self.yield_crops = list(self.y["encoders"]["Crop"].classes_)
        self.yield_states = list(self.y["encoders"]["State"].classes_)
        self.seasons = list(self.y["encoders"]["Season"].classes_)
        self.price_crops = sorted(self.p["crop_models"])
        self.price_states = sorted({s for v in self.p["states_by_crop"].values() for s in v})

    @classmethod
    def load(cls, path: Path) -> "AgriPredict":
        import joblib

        return cls(joblib.load(path))

    # ------------------------------------------------------------------ yield
    def predict_yield(self, crop: str, state: str, season: str,
                      farm_area_hectares: float | None = None) -> dict:
        crop = _resolve(crop, self.yield_crops, "crop", CROP_ALIASES)
        state = _resolve(state, self.yield_states, "state")
        season = _resolve(season, self.seasons, "season")
        key = f"{crop}|{state}|{season}"
        y = self.y
        warnings = []
        n_hist = y["seen_combos"].get(key, 0)
        if n_hist == 0:
            warnings.append(f"No historical records for {crop} in {state} during {season}; "
                            f"this prediction is an extrapolation and unreliable.")
        elif n_hist < 5:
            warnings.append(f"Only {n_hist} historical records for this combination; low confidence.")

        clim = y["climate"].get(f"{state}|{season}") or y["climate_state"][state]
        area = y["typical_area"].get(key, y["typical_area_crop"][crop])
        per_ha = y["inputs_per_ha"][crop]
        enc = y["encoders"]
        row = {
            "Crop_enc": enc["Crop"].transform([crop])[0],
            "State_enc": enc["State"].transform([state])[0],
            "Season_enc": enc["Season"].transform([season])[0],
            "Area": area,
            "Temperature": clim["Temperature"], "Humidity": clim["Humidity"],
            "Rainfall": clim["Rainfall"],
            "Fertilizer": per_ha["fert_ha"] * area, "Pesticide": per_ha["pest_ha"] * area,
            "Crop_Year": y["year_range"][1],
        }
        X = pd.DataFrame([row])[y["features"]].astype(float)
        pred = float(y["model"].predict(X)[0])

        out = {
            "crop": crop, "state": state.title(), "season": season,
            "predicted_yield_tonnes_per_hectare": round(pred, 3),
            "predicted_yield_quintals_per_hectare": round(pred * 10, 2),
            "historical_records_for_combination": n_hist,
            "model": {"type": "RandomForestRegressor (AgriPredict AI)",
                      "test_r2": y["metrics"]["r2"], "test_mae_t_per_ha": y["metrics"]["mae"],
                      "trained_on_years": y["year_range"]},
            "assumptions": "Typical state-level climate, fertiliser and pesticide use for this "
                           "crop/state/season. Predicts an average yield, not a specific farm's.",
            "warnings": warnings,
        }
        if crop in {"Coconut", "Cotton(lint)"}:
            out["warnings"].append("Units for this crop differ in the source data "
                                   "(nuts or bales, not tonnes); treat the number as relative.")
        if farm_area_hectares:
            if farm_area_hectares <= 0:
                raise ToolInputError("farm_area_hectares must be positive")
            out["farm_area_hectares"] = farm_area_hectares
            out["estimated_production_tonnes"] = round(pred * farm_area_hectares, 2)
        return out

    # ------------------------------------------------------------------ price
    def predict_price(self, crop: str, state: str, month, arrival_tonnes: float | None = None) -> dict:
        crop_key = _resolve(crop, self.price_crops, "crop (price model supports only these)",
                            PRICE_ALIASES)
        states = self.p["states_by_crop"][crop_key]
        state = _resolve(state, states, f"state for {crop_key}")
        m = _month(month)
        season = season_from_month(m)
        p = self.p
        if arrival_tonnes is None:
            arrival = p["arrivals"].get(f"{crop_key}|{state}|{season}", p["arrivals_crop"][crop_key])
            arrival_note = "typical daily market arrival for this crop/state/season"
        else:
            if arrival_tonnes < 0:
                raise ToolInputError("arrival_tonnes cannot be negative")
            arrival, arrival_note = float(arrival_tonnes), "provided by user"

        crop_r2 = p["crop_metrics"][crop_key]["r2"]
        if crop_r2 > p["use_crop_model_if_r2_above"]:
            enc, model, used = p["crop_encoders"][crop_key], p["crop_models"][crop_key], f"{crop_key}-specific"
            met = p["crop_metrics"][crop_key]
            crop_label = enc["Crop"].classes_[0]
        else:
            enc, model, used = p["global_encoders"], p["global_model"], "global (all crops)"
            met = p["global_metrics"]
            crop_label = _resolve(crop_key, list(enc["Crop"].classes_), "crop")
        if state not in enc["State"].classes_ or season not in enc["Season"].classes_:
            raise ToolInputError(f"No price data for {crop_key} in {state} during {season}")
        X = pd.DataFrame([[enc["Crop"].transform([crop_label])[0], enc["State"].transform([state])[0],
                            enc["Season"].transform([season])[0], arrival]],
                          columns=p["features"]).astype(float)
        pred = float(model.predict(X)[0])
        return {
            "crop": crop_key.title(), "state": state, "month": m, "season": season,
            "predicted_modal_price_rs_per_quintal": round(pred, 0),
            "arrival_tonnes_used": round(arrival, 2), "arrival_source": arrival_note,
            "model": {"used": used, "test_r2": met["r2"], "test_mae_rs": round(met["mae"], 0),
                      "data_period": p["date_range"]},
            "caveat": "Statistical estimate from historical mandi data, not a live price. "
                      "Check today's price on eNAM or Agmarknet before selling.",
        }

    # ------------------------------------------------------------------ tools
    def tools(self) -> list[Tool]:
        yield_tool = Tool(
            name="predict_crop_yield",
            description=(
                "Predict the average crop yield (tonnes and quintals per hectare) for a crop in an "
                "Indian state and season, using a Random Forest model trained on 1997-2019 "
                "government crop data. Optionally give the farmer's land area to estimate total "
                f"production. States covered: {', '.join(s.title() for s in self.yield_states)}."),
            parameters={
                "type": "object",
                "properties": {
                    "crop": {"type": "string", "description": "Crop name in English, e.g. Rice, "
                             "Wheat, Maize, Arhar/Tur, Groundnut, Cotton(lint)"},
                    "state": {"type": "string", "description": "Indian state in English"},
                    "season": {"type": "string", "enum": self.seasons},
                    "farm_area_hectares": {"type": "number", "description": "Optional. 1 acre = 0.405 ha"},
                },
                "required": ["crop", "state", "season"],
            },
            fn=self.predict_yield,
        )
        price_tool = Tool(
            name="predict_market_price",
            description=(
                "Estimate the modal mandi (market) price in Rs per quintal for a crop in a state "
                f"and month, from 2021-2026 market data. Crops supported: {', '.join(self.price_crops)}. "
                "Not a live price."),
            parameters={
                "type": "object",
                "properties": {
                    "crop": {"type": "string", "enum": self.price_crops},
                    "state": {"type": "string", "description": "Indian state in English"},
                    "month": {"type": "integer", "minimum": 1, "maximum": 12},
                    "arrival_tonnes": {"type": "number",
                                       "description": "Optional market arrival quantity in tonnes"},
                },
                "required": ["crop", "state", "month"],
            },
            fn=self.predict_price,
        )
        return [yield_tool, price_tool]
