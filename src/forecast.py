"""
forecast.py
-----------
Inference layer for the end-to-end product (used by app.py and the CLI).

  load_final()            load the deployed model and its model card
  forecast_zone()         recursive multi-day forecast for one zone
  horizon_backtest()      how the error grows with the forecast horizon

Command line:
    python src/forecast.py --zone Namakkal --days 7
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from config import INTEGRATED, ZONES
from modeling import EXOG, FEATURES, MODEL_DIR, TARGET, build_features

FINAL_MODEL = MODEL_DIR / "final_model.joblib"
MODEL_CARD = MODEL_DIR / "model_card.json"
HISTORY_DAYS = 45          # enough history to rebuild every lag / rolling feature


def single_thread(model):
    """Row-at-a-time prediction is faster without the thread-pool overhead."""
    inner = getattr(model, "estimator_", None)
    if inner is not None and hasattr(inner, "n_jobs"):
        inner.n_jobs = 1
    return model


def load_final():
    model = single_thread(joblib.load(FINAL_MODEL))
    return model, json.loads(MODEL_CARD.read_text(encoding="utf-8"))


def load_history() -> pd.DataFrame:
    return pd.read_csv(INTEGRATED, parse_dates=["Date"])


def forecast_zone(model, history: pd.DataFrame, zone: str, days: int = 7, *,
                  origin: pd.Timestamp | None = None, maize_change_pct: float = 0.0,
                  diesel_change_pct: float = 0.0, outbreak: bool = False) -> pd.DataFrame:
    """Recursive forecast: each predicted day is fed back in as history for the next one.

    Future values of the exogenous drivers are unknown, so the last observed
    values are carried forward. The optional what-if arguments shift those
    carried-forward assumptions (feed / fuel price change, active outbreak).
    """
    h = history[history["Zone"] == zone].sort_values("Date")
    if origin is not None:
        h = h[h["Date"] <= origin]
    h = h.tail(HISTORY_DAYS).reset_index(drop=True)[["Zone", "Date", TARGET] + EXOG].copy()

    last = h.iloc[-1]
    assumed = {"Maize_Price": last["Maize_Price"] * (1 + maize_change_pct / 100),
               "Diesel_Price": last["Diesel_Price"] * (1 + diesel_change_pct / 100),
               "Temperature": last["Temperature"], "Humidity": last["Humidity"],
               "Bird_Flu": 1 if outbreak else int(last["Bird_Flu"])}
    if maize_change_pct or diesel_change_pct or outbreak:
        # a what-if applies from the forecast origin, so the first forecast day already sees it
        for k in ("Maize_Price", "Diesel_Price", "Bird_Flu"):
            h.loc[h.index[-1], k] = assumed[k]

    out = []
    for step_no in range(1, days + 1):
        nxt = {"Zone": zone, "Date": h["Date"].iloc[-1] + pd.Timedelta(days=1), TARGET: np.nan,
               **assumed}
        h = pd.concat([h, pd.DataFrame([nxt])], ignore_index=True)
        feats = build_features(h).iloc[[-1]]
        pred = float(model.predict(feats[FEATURES])[0])
        h.loc[h.index[-1], TARGET] = pred
        out.append({"Zone": zone, "Date": nxt["Date"], "Horizon": step_no, "Forecast": pred})
        h = h.tail(HISTORY_DAYS).reset_index(drop=True)
    return pd.DataFrame(out)


def horizon_backtest(model, history: pd.DataFrame, test_start: pd.Timestamp, max_h: int = 14,
                     step_days: int = 3) -> pd.DataFrame:
    """Recursive forecasts from many origins in the test window -> MAE by horizon vs persistence."""
    rows = []
    model = single_thread(model)
    last_date = history["Date"].max()
    origins = pd.date_range(test_start - pd.Timedelta(days=1), last_date - pd.Timedelta(days=max_h),
                            freq=f"{step_days}D")
    for zone in ZONES:
        actual = history[history["Zone"] == zone].set_index("Date")[TARGET]
        for origin in origins:
            fc = forecast_zone(model, history, zone, max_h, origin=origin)
            base = actual.loc[origin]
            for r in fc.itertuples(index=False):
                a = actual.loc[r.Date]
                rows.append({"Zone": zone, "Origin": origin, "Horizon": r.Horizon,
                             "AE_model": abs(a - r.Forecast), "AE_naive": abs(a - base)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Next-N-day egg price forecast for one zone")
    ap.add_argument("--zone", default="Namakkal", choices=ZONES)
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    model, card = load_final()
    fc = forecast_zone(model, load_history(), args.zone, args.days)
    print(f"Model: {card['final_model']} | one-step test MAE Rs {card['test_metrics']['MAE']:.2f} "
          "per 100 eggs")
    print(fc.assign(Date=fc["Date"].dt.date, Forecast=fc["Forecast"].round(2)).to_string(index=False))


if __name__ == "__main__":
    main()
