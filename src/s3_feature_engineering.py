"""
s3_feature_engineering.py
-------------------------
Section 3 - Data Transformation and Feature Engineering.

Built on the integrated dataset from Section 4 (run order 1-2-4-3-5-6).

  Encoding ........ Zone one-hot encoded into 6 binary indicator columns
  Lag features .... Price_lag1, lag7, lag14, lag30 (per zone)
  Rolling ......... Rolling_mean_7, Rolling_std_7, Rolling_mean_30 (per zone)
  Cyclical time ... Month_sin / Month_cos
  Flags ........... Is_Festival_Season (Oct-Dec), Bird_Flu (from Section 4)
  Scaling ......... z-score (StandardScaler) on continuous predictors,
                    fit on the TRAINING part of the timeline only
  Selection ....... LASSO (alpha = 0.05) on a chronological 80/20 split

Leakage guard: rolling windows are computed on the price series shifted by
one day, so every feature for day t uses information up to day t-1 only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURES_SCALED,
    FEATURES_UNSCALED,
    FESTIVAL_MONTHS,
    INTEGRATED,
    LAGS,
    LASSO_ALPHA,
    REPORT_DIR,
    ROLL_LONG,
    ROLL_SHORT,
    TARGET,
    TRAIN_FRACTION,
    ZONES,
)
from utils import banner, save_table, step

CONTINUOUS = (
    ["Maize_Price", "Diesel_Price", "Temperature", "Humidity"]
    + [f"Price_lag{k}" for k in LAGS]
    + [f"Rolling_mean_{ROLL_SHORT}", f"Rolling_std_{ROLL_SHORT}", f"Rolling_mean_{ROLL_LONG}"]
    + ["Month_sin", "Month_cos"]
)
BINARY = ["Is_Festival_Season", "Bird_Flu"] + [f"Zone_{z}" for z in ZONES]
FEATURES = CONTINUOUS + BINARY


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Zone", "Date"]).reset_index(drop=True)
    g = df.groupby("Zone")[TARGET]

    for k in LAGS:
        df[f"Price_lag{k}"] = g.shift(k)

    past = g.shift(1)  # yesterday's price - rolling stats never see day t
    by_zone = past.groupby(df["Zone"])
    df[f"Rolling_mean_{ROLL_SHORT}"] = by_zone.transform(lambda s: s.rolling(ROLL_SHORT).mean())
    df[f"Rolling_std_{ROLL_SHORT}"] = by_zone.transform(lambda s: s.rolling(ROLL_SHORT).std())
    df[f"Rolling_mean_{ROLL_LONG}"] = by_zone.transform(lambda s: s.rolling(ROLL_LONG).mean())

    month = df["Date"].dt.month
    df["Month_sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    df["Is_Festival_Season"] = month.isin(FESTIVAL_MONTHS).astype(int)

    for z in ZONES:
        df[f"Zone_{z}"] = (df["Zone"] == z).astype(int)

    before = len(df)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    step(f"dropped {before - len(df)} leading-window rows "
         f"({(before - len(df)) // len(ZONES)} per zone) -> {len(df):,} model-ready rows")
    return df


def chronological_split(df: pd.DataFrame):
    dates = np.sort(df["Date"].unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * TRAIN_FRACTION) - 1])
    df["Split"] = np.where(df["Date"] <= cutoff, "train", "test")
    return df, cutoff


def scale(df: pd.DataFrame):
    scaler = StandardScaler()
    train = df["Split"] == "train"
    scaler.fit(df.loc[train, CONTINUOUS])
    scaled = df.copy()
    scaled[CONTINUOUS] = scaler.transform(df[CONTINUOUS])
    params = pd.DataFrame({"Feature": CONTINUOUS, "Train_Mean": scaler.mean_,
                           "Train_Std": scaler.scale_})
    return scaled, params


def lasso_selection(scaled: pd.DataFrame):
    train = scaled[scaled["Split"] == "train"]
    test = scaled[scaled["Split"] == "test"]
    model = Lasso(alpha=LASSO_ALPHA, max_iter=100_000, random_state=0)
    model.fit(train[FEATURES], train[TARGET])
    coef = pd.DataFrame({"Feature": FEATURES, "LASSO_Coefficient": model.coef_})
    coef["Abs"] = coef["LASSO_Coefficient"].abs()
    coef = coef.sort_values("Abs", ascending=False).drop(columns="Abs")
    coef["Selected"] = np.where(coef["LASSO_Coefficient"].abs() > 1e-6, "Retained", "Dropped")
    pred = model.predict(test[FEATURES])
    fit = {"test_MAE": mean_absolute_error(test[TARGET], pred),
           "test_R2": r2_score(test[TARGET], pred),
           "train_rows": len(train), "test_rows": len(test)}
    return coef, fit


def main():
    banner("SECTION 3 - DATA TRANSFORMATION AND FEATURE ENGINEERING")
    df = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    fe = engineer(df)
    fe, cutoff = chronological_split(fe)
    step(f"chronological split: train <= {cutoff.date()} < test "
         f"({(fe['Split'] == 'train').sum():,} / {(fe['Split'] == 'test').sum():,} rows)")

    scaled, params = scale(fe)
    coef, fit = lasso_selection(scaled)

    retained = coef[coef["Selected"] == "Retained"]
    dropped = coef[coef["Selected"] == "Dropped"]["Feature"].tolist()
    print("\nLASSO feature selection (alpha = %.2f), ranked by |coefficient|:" % LASSO_ALPHA)
    print(retained.round(3).to_string(index=False))
    print("Dropped (coefficient shrunk to zero):", ", ".join(dropped) or "none")
    print(f"Hold-out check: MAE = {fit['test_MAE']:.2f} INR, R2 = {fit['test_R2']:.3f}")

    cols = ["Date", "Zone", TARGET] + FEATURES + ["Split"]
    fe[cols].assign(Date=fe["Date"].dt.strftime("%Y-%m-%d")).round(4).to_csv(FEATURES_UNSCALED, index=False)
    scaled[cols].assign(Date=scaled["Date"].dt.strftime("%Y-%m-%d")).round(6).to_csv(FEATURES_SCALED, index=False)
    step(f"saved: data/processed/{FEATURES_UNSCALED.name} (engineered, original units)")
    step(f"saved: data/processed/{FEATURES_SCALED.name} (scaled, model-ready)")

    catalogue = pd.DataFrame(
        [(f, "continuous (z-scored)") for f in CONTINUOUS] + [(f, "binary (0/1)") for f in BINARY],
        columns=["Feature", "Type"])
    save_table(catalogue, "s3_feature_catalogue")
    save_table(params.round(4), "s3_scaler_parameters")
    save_table(coef.round(4), "s3_lasso_coefficients")

    lines = ["# Section 3 - Data Transformation and Feature Engineering\n",
             f"- Model-ready rows after dropping leading-window nulls: **{len(fe):,}**\n",
             f"- Chronological split: train up to **{cutoff.date()}**, test after "
             f"({fit['train_rows']:,} / {fit['test_rows']:,} rows)\n",
             "- Scaler fitted on the training rows only (no look-ahead leakage).\n",
             "- Rolling features use the price shifted by one day, so they never include the "
             "day being predicted.\n",
             "## Feature catalogue\n", catalogue.to_markdown(index=False), "\n",
             f"## LASSO feature selection (alpha = {LASSO_ALPHA})\n",
             retained.round(3).to_markdown(index=False), "\n",
             f"**Dropped (coefficient shrunk to zero):** {', '.join(dropped) or 'none'}\n",
             f"\nIllustrative hold-out fit of the LASSO itself: MAE = {fit['test_MAE']:.2f} INR, "
             f"R2 = {fit['test_R2']:.3f}. This is a feature-selection pass, not the final model.\n"]
    (REPORT_DIR / "s3_feature_engineering_report.md").write_text("\n".join(lines), encoding="utf-8")
    step("report saved: outputs/reports/s3_feature_engineering_report.md")
    return fe, coef, fit


if __name__ == "__main__":
    main()
