"""Train the AgriPredict models and save one bundle for Krishi Copilot.

This reproduces the training in AgriPredict AI (cy.py and mp.py): same
features, same Random Forest settings, same 80/20 split with random_state=42.
Results therefore match the original project.

It also saves serving metadata that the original Flask app was missing:
  * the list of valid crops / states / seasons (so bad inputs are rejected,
    not silently encoded as 0)
  * typical climate per state+season, in the same units the model was
    trained on (avoids train/serve skew from feeding a 7-day forecast)
  * typical fertiliser and pesticide use per hectare, per crop
  * typical state-level crop area (the model's "Area" feature is state-level)
  * typical market arrivals per crop+state+season for the price model
  * test-set metrics for every model

Usage:
    python scripts/build_models.py            # writes artifacts/agripredict_bundle.joblib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "agripredict"
OUT = ROOT / "artifacts" / "agripredict_bundle.joblib"

YIELD_FEATURES = ["Crop_enc", "State_enc", "Season_enc", "Area", "Temperature",
                  "Humidity", "Rainfall", "Fertilizer", "Pesticide", "Crop_Year"]
PRICE_FEATURES = ["Crop_enc", "State_enc", "Season_enc", "Arrival"]
RF_EXTRA: dict = {}  # set by --compact
PRICE_CROPS = ["rice", "jowar", "bajra", "groundnut", "urad", "moong", "maize"]


def season_from_month(month: int) -> str:
    """Same rule as AgriPredict mp.py."""
    if month in (6, 7, 8, 9, 10):
        return "Kharif"
    if month in (11, 12, 1, 2, 3):
        return "Rabi"
    return "Summer"


def metrics(y_true, y_pred) -> dict:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


def build_yield() -> dict:
    df = pd.read_csv(DATA / "crop_yield_withMonthlyCLimateData.csv")
    df = df.drop(columns=["Production", "Annual_Rainfall"], errors="ignore")
    df["Crop"] = df["Crop"].str.strip()

    enc = {c: LabelEncoder().fit(df[c]) for c in ("Crop", "State", "Season")}
    for c, e in enc.items():
        df[f"{c}_enc"] = e.transform(df[c])

    X, y = df[YIELD_FEATURES], df["Yield"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, **RF_EXTRA).fit(X_tr, y_tr)
    m = metrics(y_te, model.predict(X_te))
    m.update({"n_train": len(X_tr), "n_test": len(X_te)})

    # --- serving metadata -------------------------------------------------
    climate = (df.groupby(["State", "Season"])[["Temperature", "Humidity", "Rainfall"]]
                 .median().round(3))
    climate_state = df.groupby("State")[["Temperature", "Humidity", "Rainfall"]].median().round(3)
    per_ha = df.assign(fert_ha=df.Fertilizer / df.Area, pest_ha=df.Pesticide / df.Area)
    inputs_per_ha = per_ha.groupby("Crop")[["fert_ha", "pest_ha"]].median().round(4)
    seen = df.groupby(["Crop", "State", "Season"]).size()
    # The model's "Area" feature is the crop's total area in a state (thousands of ha),
    # not one farmer's plot. At serving time we feed the typical state-level area and
    # use the farmer's own area only to scale production.
    typical_area = df.groupby(["Crop", "State", "Season"])["Area"].median()
    typical_area_crop = df.groupby("Crop")["Area"].median()

    return {
        "model": model,
        "encoders": enc,
        "features": YIELD_FEATURES,
        "metrics": m,
        "climate": {f"{s}|{se}": r.to_dict() for (s, se), r in climate.iterrows()},
        "climate_state": {s: r.to_dict() for s, r in climate_state.iterrows()},
        "inputs_per_ha": {c: r.to_dict() for c, r in inputs_per_ha.iterrows()},
        "seen_combos": {f"{c}|{s}|{se}": int(n) for (c, s, se), n in seen.items()},
        "typical_area": {f"{c}|{s}|{se}": float(a) for (c, s, se), a in typical_area.items()},
        "typical_area_crop": typical_area_crop.to_dict(),
        "year_range": [int(df.Crop_Year.min()), int(df.Crop_Year.max())],
        "unit": "tonnes per hectare (Production / Area)",
    }


def _prep_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"Commodity": "Crop"}).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Season"] = df["Date"].dt.month.apply(season_from_month)
    return df


def build_price() -> dict:
    crop_models, crop_metrics, crop_enc = {}, {}, {}
    for crop in PRICE_CROPS:
        df = _prep_price(pd.read_csv(DATA / f"{crop}.csv"))
        enc = {c: LabelEncoder().fit(df[c]) for c in ("Crop", "State", "Season")}
        for c, e in enc.items():
            df[f"{c}_enc"] = e.transform(df[c])
        X, y = df[PRICE_FEATURES], df["Price"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, **RF_EXTRA).fit(X_tr, y_tr)
        crop_models[crop] = model
        crop_enc[crop] = enc
        crop_metrics[crop] = metrics(y_te, model.predict(X_te)) | {"n_rows": len(df)}
        print(f"  price/{crop}: {crop_metrics[crop]}")

    g = _prep_price(pd.read_csv(DATA / "global_dataset.csv"))
    genc = {c: LabelEncoder().fit(g[c]) for c in ("Crop", "State", "Season")}
    for c, e in genc.items():
        g[f"{c}_enc"] = e.transform(g[c])
    X, y = g[PRICE_FEATURES], g["Price"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    gmodel = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, **RF_EXTRA).fit(X_tr, y_tr)
    gm = metrics(y_te, gmodel.predict(X_te)) | {"n_rows": len(g)}

    g["crop_key"] = g["Crop"].str.lower()
    arrivals = g.groupby(["crop_key", "State", "Season"])["Arrival"].median().round(3)
    arrivals_crop = g.groupby("crop_key")["Arrival"].median().round(3)
    states = g.groupby("crop_key")["State"].unique()

    return {
        "crop_models": crop_models,
        "crop_encoders": crop_enc,
        "crop_metrics": crop_metrics,
        "global_model": gmodel,
        "global_encoders": genc,
        "global_metrics": gm,
        "features": PRICE_FEATURES,
        "use_crop_model_if_r2_above": 0.5,  # same rule as AgriPredict app.py
        "arrivals": {f"{c}|{s}|{se}": float(v) for (c, s, se), v in arrivals.items()},
        "arrivals_crop": arrivals_crop.to_dict(),
        "states_by_crop": {c: sorted(v.tolist()) for c, v in states.items()},
        "date_range": [str(g.Date.min().date()), str(g.Date.max().date())],
        "unit": "Rs per quintal (modal price)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--compact", action="store_true",
                    help="min_samples_leaf=5: ~10x smaller file for free hosting; "
                         "compare metrics against the full build before using it")
    args = ap.parse_args()
    if args.compact:
        RF_EXTRA["min_samples_leaf"] = 5

    print("Training yield model ...")
    y = build_yield()
    print(f"  yield/global: {y['metrics']}")
    print("Training price models ...")
    p = build_price()
    print(f"  price/global: {p['global_metrics']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"yield": y, "price": p, "version": 1, "compact": args.compact},
                args.out, compress=3)
    report = {"yield_global": y["metrics"], "price_global": p["global_metrics"],
              "price_by_crop": p["crop_metrics"]}
    (args.out.parent / ("model_metrics_compact.json" if args.compact else "model_metrics.json")).write_text(json.dumps(report, indent=2))
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
