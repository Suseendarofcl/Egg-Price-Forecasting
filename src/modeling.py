"""
modeling.py
-----------
Shared building blocks for Review 3 (Model Building and Comparison Analysis).

  * build_features()      one feature builder used for BOTH training and live
                          forecasting, so the app can never drift from the
                          features the model was trained on
  * OffsetRegressor       sklearn-compatible wrapper that lets a model learn a
                          stationary target (price minus a known reference)
  * date_cv_splits()      expanding-window time-series CV that splits by DATE,
                          so all six zones of one day stay in the same fold
  * regression_metrics()  MAE, MSE, RMSE, R2, MAPE and within-zone R2
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from config import FESTIVAL_MONTHS, LAGS, OUTPUT_DIR, PROCESSED_DIR, ROOT_DIR, ROLL_LONG, ROLL_SHORT, ZONES

# ---------------------------------------------------------------------------
# Paths added for Review 3
# ---------------------------------------------------------------------------
MODEL_DATA = PROCESSED_DIR / "model_dataset.csv"
MODEL_DIR = ROOT_DIR / "models"
PRED_DIR = OUTPUT_DIR / "predictions"
R3_FIG_DIR = OUTPUT_DIR / "figures_review3"
R3_TABLE_DIR = OUTPUT_DIR / "tables_review3"
for _d in (MODEL_DIR, PRED_DIR, R3_FIG_DIR, R3_TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "Egg_Price"
N_SPLITS = 5
SEED = 42

# ---------------------------------------------------------------------------
# Feature set
# ---------------------------------------------------------------------------
EXOG = ["Maize_Price", "Diesel_Price", "Temperature", "Humidity", "Bird_Flu"]
EXOG_LAG = ["Maize_lag1", "Diesel_lag1", "Temp_lag1", "Humidity_lag1", "Bird_Flu_lag1"]
PRICE_LAGS = sorted(set(LAGS) | {2, 3})                       # 1, 2, 3, 7, 14, 30
LAG_FEATS = [f"Price_lag{k}" for k in PRICE_LAGS]
ROLL_FEATS = [f"Rolling_mean_{ROLL_SHORT}", f"Rolling_std_{ROLL_SHORT}", f"Rolling_mean_{ROLL_LONG}"]
GAP_FEATS = ["Gap_lag1_rm7", "Gap_lag1_rm30", "Gap_rm7_rm30"]
CAL_FEATS = ["Month_sin", "Month_cos", "Is_Festival_Season"]
ZONE_FEATS = [f"Zone_{z}" for z in ZONES]

FEATURES = LAG_FEATS + ROLL_FEATS + GAP_FEATS + EXOG_LAG + CAL_FEATS + ZONE_FEATS
SARIMAX_EXOG = EXOG_LAG + CAL_FEATS


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Turn the integrated panel (Zone, Date, Egg_Price + exogenous columns) into model features.

    Every feature for day t uses information available at the close of day t-1:
    price lags and rolling statistics are computed on the price shifted by one
    day, and the exogenous drivers (feed, fuel, weather, outbreak flag) are
    lagged by one day as well. This makes the task a true next-day forecast.
    """
    df = panel.sort_values(["Zone", "Date"]).reset_index(drop=True).copy()
    g = df.groupby("Zone")[TARGET]

    for k in PRICE_LAGS:
        df[f"Price_lag{k}"] = g.shift(k)

    past = g.shift(1)
    by_zone = past.groupby(df["Zone"])
    df[f"Rolling_mean_{ROLL_SHORT}"] = by_zone.transform(lambda s: s.rolling(ROLL_SHORT).mean())
    df[f"Rolling_std_{ROLL_SHORT}"] = by_zone.transform(lambda s: s.rolling(ROLL_SHORT).std())
    df[f"Rolling_mean_{ROLL_LONG}"] = by_zone.transform(lambda s: s.rolling(ROLL_LONG).mean())

    # "gap" features: where yesterday's price sits relative to its recent level
    df["Gap_lag1_rm7"] = df["Price_lag1"] - df[f"Rolling_mean_{ROLL_SHORT}"]
    df["Gap_lag1_rm30"] = df["Price_lag1"] - df[f"Rolling_mean_{ROLL_LONG}"]
    df["Gap_rm7_rm30"] = df[f"Rolling_mean_{ROLL_SHORT}"] - df[f"Rolling_mean_{ROLL_LONG}"]

    for src, dst in zip(EXOG, EXOG_LAG):
        df[dst] = df.groupby("Zone")[src].shift(1)

    month = df["Date"].dt.month
    df["Month_sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    df["Is_Festival_Season"] = month.isin(FESTIVAL_MONTHS).astype(int)
    for z in ZONES:
        df[f"Zone_{z}"] = (df["Zone"] == z).astype(int)
    return df


def load_model_data() -> pd.DataFrame:
    return pd.read_csv(MODEL_DATA, parse_dates=["Date"])


# ---------------------------------------------------------------------------
# Target formulation wrapper
# ---------------------------------------------------------------------------
class OffsetRegressor(BaseEstimator, RegressorMixin):
    """Fit `estimator` on (y - X[offset]) and add the offset back at predict time.

    offset=None           -> model the price level directly
    offset="Price_lag1"   -> model the day-on-day change
    offset="Rolling_mean_7" -> model the deviation from the 7-day average

    A stationary target removes the upward trend from what the model has to
    learn, which matters most for tree ensembles (they cannot predict a value
    outside the range they saw in training).
    """

    def __init__(self, estimator=None, offset=None):
        self.estimator = estimator
        self.offset = offset

    def _off(self, X):
        return 0.0 if self.offset is None else X[self.offset].to_numpy()

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.asarray(y) - self._off(X))
        self.feature_names_in_ = np.array(X.columns)
        return self

    def predict(self, X):
        return self.estimator_.predict(X) + self._off(X)


# ---------------------------------------------------------------------------
# Validation scheme
# ---------------------------------------------------------------------------
def date_cv_splits(dates: pd.Series, n_splits: int = N_SPLITS):
    """Expanding-window CV on the unique dates -> list of (train_idx, val_idx) row positions."""
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    uniq = np.sort(dates.unique())
    out = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(uniq):
        tr_mask = dates.isin(uniq[tr]).to_numpy()
        va_mask = dates.isin(uniq[va]).to_numpy()
        out.append((np.flatnonzero(tr_mask), np.flatnonzero(va_mask)))
    return out


def cv_fold_table(dates: pd.Series, n_splits: int = N_SPLITS) -> pd.DataFrame:
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    rows = []
    for i, (tr, va) in enumerate(date_cv_splits(dates, n_splits), 1):
        rows.append({"Fold": i,
                     "Train_From": dates[tr].min().date(), "Train_To": dates[tr].max().date(),
                     "Train_Rows": len(tr),
                     "Validate_From": dates[va].min().date(), "Validate_To": dates[va].max().date(),
                     "Validate_Rows": len(va)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred, zones=None) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }
    if zones is not None:
        zones = np.asarray(zones)
        out["R2_within_zone"] = float(np.mean(
            [r2_score(y_true[zones == z], y_pred[zones == z]) for z in np.unique(zones)]))
    return out
