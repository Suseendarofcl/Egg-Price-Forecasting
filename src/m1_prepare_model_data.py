"""
m1_prepare_model_data.py
------------------------
Review 3, step 1 - modelling dataset and validation design.

Builds the modelling table from the integrated dataset of Review 2, fixes the
chronological 80/20 train-test split and the 5-fold expanding-window
cross-validation folds that every model in Review 3 is judged on.

Changes from the Review-2 feature set (all made to keep the forecast honest):
  * exogenous drivers are lagged by one day (known at forecast time)
  * Price_lag2 and Price_lag3 added (PACF was significant at lags 1-5)
  * three "gap" features added (yesterday's price vs its 7/30-day level)

Output: data/processed/model_dataset.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FEATURES_UNSCALED, INTEGRATED, TRAIN_FRACTION
from modeling import (FEATURES, MODEL_DATA, R3_TABLE_DIR, TARGET, build_features,
                      cv_fold_table)
from utils import banner, step


def main() -> pd.DataFrame:
    banner("REVIEW 3 / STEP 1 - MODELLING DATASET AND VALIDATION DESIGN")
    panel = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    df = build_features(panel)

    before = len(df)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    step(f"dropped {before - len(df)} leading-window rows -> {len(df):,} model-ready rows, "
         f"{len(FEATURES)} features")

    # consistency check against the Review-2 feature file (same rows, same shared columns)
    if FEATURES_UNSCALED.exists():
        r2 = pd.read_csv(FEATURES_UNSCALED, parse_dates=["Date"])
        m = df.merge(r2, on=["Zone", "Date"], suffixes=("", "_r2"))
        shared = ["Price_lag1", "Price_lag7", "Price_lag30", "Rolling_mean_7", "Rolling_std_7",
                  "Rolling_mean_30"]
        ok = len(m) == len(r2) == len(df) and all(
            np.allclose(m[c], m[f"{c}_r2"], atol=1e-3) for c in shared)
        step(f"consistency with Review-2 feature file: {'OK' if ok else 'MISMATCH'}")
        assert ok, "feature builder disagrees with the Review-2 feature file"

    dates = np.sort(df["Date"].unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * TRAIN_FRACTION) - 1])
    df["Split"] = np.where(df["Date"] <= cutoff, "train", "test")
    n_tr, n_te = (df["Split"] == "train").sum(), (df["Split"] == "test").sum()
    step(f"chronological split: train {df['Date'].min().date()} -> {cutoff.date()} ({n_tr:,} rows) | "
         f"test {(cutoff + pd.Timedelta(days=1)).date()} -> {df['Date'].max().date()} ({n_te:,} rows)")

    cols = ["Date", "Zone", TARGET] + FEATURES + ["Split"]
    df[cols].assign(Date=df["Date"].dt.strftime("%Y-%m-%d")).round(4).to_csv(MODEL_DATA, index=False)
    step(f"saved: data/processed/{MODEL_DATA.name}")

    train = df[df["Split"] == "train"].sort_values(["Date", "Zone"]).reset_index(drop=True)
    folds = cv_fold_table(train["Date"])
    print(folds.to_string(index=False))
    folds.to_csv(R3_TABLE_DIR / "r3_cv_folds.csv", index=False)

    split = pd.DataFrame([
        ("Model-ready rows", len(df)), ("Features", len(FEATURES)),
        ("Train rows", n_tr), ("Test rows", n_te),
        ("Train period", f"{df['Date'].min().date()} to {cutoff.date()}"),
        ("Test period", f"{(cutoff + pd.Timedelta(days=1)).date()} to {df['Date'].max().date()}"),
        ("Train days per zone", n_tr // 6), ("Test days per zone", n_te // 6),
    ], columns=["Item", "Value"])
    split.to_csv(R3_TABLE_DIR / "r3_split_summary.csv", index=False)
    return df


if __name__ == "__main__":
    main()
