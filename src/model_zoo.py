"""
model_zoo.py
------------
Definitions of every candidate model and the shared train / cross-validate /
test routine used by the Review-3 scripts.

Candidates
  Naive (persistence) ..... tomorrow = today; the benchmark every model must beat
  Ridge Regression ........ regularised linear model on the engineered features
  SARIMAX ................. per-zone ARIMA with exogenous regressors (statistical)
  Random Forest ........... bagged decision trees (non-linear)
  LightGBM ................ gradient-boosted decision trees (non-linear)
  GRU ..................... recurrent neural network on 30-day sequences
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import ZONES
from modeling import (FEATURES, SARIMAX_EXOG, SEED, TARGET, OffsetRegressor, date_cv_splits,
                      regression_metrics)

MODEL_ORDER = ["Naive (persistence)", "Ridge Regression", "SARIMAX", "Random Forest",
               "LightGBM", "GRU"]
MODEL_COLORS = {
    "Naive (persistence)": "#8c8b85",
    "Ridge Regression": "#2a78d6",
    "SARIMAX": "#eb6834",
    "Random Forest": "#1baf7a",
    "LightGBM": "#eda100",
    "GRU": "#e87ba4",
}


# ---------------------------------------------------------------------------
# scikit-learn style candidates
# ---------------------------------------------------------------------------
def make_ridge(alpha: float = 1.0, offset=None) -> OffsetRegressor:
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
    return OffsetRegressor(estimator=pipe, offset=offset)


def make_rf(offset=None, **params) -> OffsetRegressor:
    base = dict(n_estimators=200, random_state=SEED, n_jobs=-1)
    base.update(params)
    return OffsetRegressor(estimator=RandomForestRegressor(**base), offset=offset)


def make_lgbm(offset=None, **params) -> OffsetRegressor:
    base = dict(random_state=SEED, verbose=-1, n_jobs=1, deterministic=True, force_row_wise=True)
    base.update(params)
    return OffsetRegressor(estimator=LGBMRegressor(**base), offset=offset)


class NaiveModel:
    """Persistence benchmark: the forecast for day t is the price on day t-1."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["Price_lag1"].to_numpy()


# ---------------------------------------------------------------------------
# Shared evaluation routine for tabular models
# ---------------------------------------------------------------------------
def split_frames(df: pd.DataFrame):
    train = df[df["Split"] == "train"].sort_values(["Date", "Zone"]).reset_index(drop=True)
    test = df[df["Split"] == "test"].sort_values(["Date", "Zone"]).reset_index(drop=True)
    return train, test


def run_tabular(model, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """5-fold expanding-window CV on the training period, then fit on all of it and score the test set."""
    X, y = train[FEATURES], train[TARGET]
    oof = np.full(len(train), np.nan)
    fold_mae, fold_rmse = [], []
    for tr, va in date_cv_splits(train["Date"]):
        m = _clone(model).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[va])
        oof[va] = p
        fold_mae.append(np.mean(np.abs(y.iloc[va] - p)))
        fold_rmse.append(np.sqrt(np.mean((y.iloc[va] - p) ** 2)))
    t0 = time.time()
    fitted = _clone(model).fit(X, y)
    fit_s = time.time() - t0
    return {"model": fitted, "cv_pred": oof, "fold_mae": fold_mae, "fold_rmse": fold_rmse,
            "train_pred": fitted.predict(X), "test_pred": fitted.predict(test[FEATURES]),
            "fit_seconds": fit_s}


def _clone(model):
    from sklearn.base import clone
    return clone(model) if hasattr(model, "get_params") else model


# ---------------------------------------------------------------------------
# SARIMAX (one model per zone)
# ---------------------------------------------------------------------------
BURN_IN = 10   # first in-sample predictions are dominated by the filter initialisation

def _sarimax_zone(z: pd.DataFrame, n_train: int, n_end: int, order: tuple) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = z[TARGET].to_numpy()[:n_end]
    ex = z[SARIMAX_EXOG].to_numpy(float)[:n_end]
    mu, sd = ex[:n_train].mean(axis=0), ex[:n_train].std(axis=0)
    sd[sd == 0] = 1.0
    ex = (ex - mu) / sd
    trend = "c" if order[1] == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y[:n_train], exog=ex[:n_train], order=order, trend=trend).fit(
            disp=False, maxiter=200)
        full = res.apply(y, exog=ex)                      # same parameters, no re-fit
        pred = full.predict(start=n_train, end=n_end - 1)  # one-step-ahead forecasts
        fitted = res.predict(start=BURN_IN, end=n_train - 1)
    return np.asarray(pred), np.asarray(fitted)


def sarimax_predict(df: pd.DataFrame, train_end, pred_end, orders: dict) -> pd.DataFrame:
    """Fit each zone on dates <= train_end and forecast one step ahead up to pred_end."""
    out = []
    for zone in ZONES:
        z = df[df["Zone"] == zone].sort_values("Date").reset_index(drop=True)
        n_train = int((z["Date"] <= train_end).sum())
        n_end = int((z["Date"] <= pred_end).sum())
        pred, _ = _sarimax_zone(z, n_train, n_end, orders[zone])
        out.append(pd.DataFrame({"Zone": zone, "Date": z["Date"].iloc[n_train:n_end].values,
                                 "Pred": pred}))
    return pd.concat(out, ignore_index=True)


def run_sarimax(df: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, orders: dict) -> dict:
    key = ["Date", "Zone"]
    oof = pd.Series(np.nan, index=train.index)
    fold_mae, fold_rmse = [], []
    for tr, va in date_cv_splits(train["Date"]):
        p = sarimax_predict(df, train["Date"].iloc[tr].max(), train["Date"].iloc[va].max(), orders)
        m = train.iloc[va][key + [TARGET]].merge(p, on=key, how="left")
        oof.iloc[va] = m["Pred"].to_numpy()
        fold_mae.append(np.mean(np.abs(m[TARGET] - m["Pred"])))
        fold_rmse.append(np.sqrt(np.mean((m[TARGET] - m["Pred"]) ** 2)))
    t0 = time.time()
    p = sarimax_predict(df, train["Date"].max(), test["Date"].max(), orders)
    fit_s = time.time() - t0
    test_pred = test[key].merge(p, on=key, how="left")["Pred"].to_numpy()

    # in-sample one-step fit on the training period (for the train-vs-test gap)
    fitted_all = []
    for zone in ZONES:
        z = df[df["Zone"] == zone].sort_values("Date").reset_index(drop=True)
        n_train = int((z["Date"] <= train["Date"].max()).sum())
        _, fitted = _sarimax_zone(z, n_train, n_train + 1, orders[zone])
        fitted_all.append(pd.DataFrame({"Zone": zone, "Date": z["Date"].iloc[BURN_IN:n_train].values,
                                        "Pred": fitted}))
    tr_pred = train[key].merge(pd.concat(fitted_all), on=key, how="left")["Pred"]
    return {"model": None, "cv_pred": oof.to_numpy(), "fold_mae": fold_mae, "fold_rmse": fold_rmse,
            "train_pred": tr_pred.to_numpy(), "test_pred": test_pred, "fit_seconds": fit_s}


# ---------------------------------------------------------------------------
# GRU (TensorFlow optional - results are cached in models/cache/)
# ---------------------------------------------------------------------------
def run_gru(panel: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> dict:
    import gru_model as G
    key = ["Date", "Zone"]
    first = train["Date"].min()
    oof = pd.Series(np.nan, index=train.index)
    fold_mae, fold_rmse = [], []
    for tr, va in date_cv_splits(train["Date"]):
        p, _, _ = G.fit_predict(panel, train["Date"].iloc[tr].max(), train["Date"].iloc[va].min(),
                                train["Date"].iloc[va].max(), first, **cfg)
        m = train.iloc[va][key + [TARGET]].merge(p[key + ["Pred"]], on=key, how="left")
        oof.iloc[va] = m["Pred"].to_numpy()
        fold_mae.append(float(np.mean(np.abs(m[TARGET] - m["Pred"]))))
        fold_rmse.append(float(np.sqrt(np.mean((m[TARGET] - m["Pred"]) ** 2))))
    t0 = time.time()
    p, hist, fit_pred = G.fit_predict(panel, train["Date"].max(), test["Date"].min(),
                                      test["Date"].max(), first, **cfg)
    fit_s = time.time() - t0
    return {"model": None, "cv_pred": oof.to_numpy(), "fold_mae": fold_mae, "fold_rmse": fold_rmse,
            "train_pred": train[key].merge(fit_pred[key + ["Pred"]], on=key, how="left")["Pred"].to_numpy(),
            "test_pred": test[key].merge(p[key + ["Pred"]], on=key, how="left")["Pred"].to_numpy(),
            "fit_seconds": fit_s, "history": hist, "config": cfg}


def save_cached(res: dict, path) -> None:
    import json
    out = {k: (np.asarray(v).tolist() if k.endswith("_pred") else v)
           for k, v in res.items() if k != "model"}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


def load_cached(path) -> dict:
    import json
    res = json.loads(path.read_text(encoding="utf-8"))
    for k in ("cv_pred", "train_pred", "test_pred"):
        res[k] = np.array([np.nan if v is None else v for v in res[k]], dtype=float)
    res["model"] = None
    return res


# ---------------------------------------------------------------------------
# Result bookkeeping
# ---------------------------------------------------------------------------
def summarise(name: str, stage: str, res: dict, train: pd.DataFrame, test: pd.DataFrame,
              config: str = "") -> dict:
    te = regression_metrics(test[TARGET], res["test_pred"], test["Zone"])
    ok = ~np.isnan(res["train_pred"])
    row = {"Model": name, "Stage": stage, "Configuration": config,
           "CV_MAE_mean": float(np.mean(res["fold_mae"])), "CV_MAE_std": float(np.std(res["fold_mae"])),
           "CV_RMSE_mean": float(np.mean(res["fold_rmse"])),
           "Train_MAE": float(np.mean(np.abs(train[TARGET].to_numpy()[ok] - res["train_pred"][ok]))),
           "Fit_seconds": round(res["fit_seconds"], 2)}
    row.update({f"Test_{k}": v for k, v in te.items()})
    for i, v in enumerate(res["fold_mae"], 1):
        row[f"Fold{i}_MAE"] = float(v)
    return row


def record(name: str, stage: str, res: dict, train: pd.DataFrame, test: pd.DataFrame,
           config: str = "") -> dict:
    """Persist predictions + metrics of one (model, stage) run so later steps can compare them."""
    from modeling import PRED_DIR, R3_TABLE_DIR
    col = f"{name} [{stage}]"
    for fname, frame, pred in (("test_predictions.csv", test, res["test_pred"]),
                               ("cv_predictions.csv", train, res["cv_pred"])):
        path = PRED_DIR / fname
        if path.exists():
            wide = pd.read_csv(path)
        else:
            wide = frame[["Date", "Zone"]].copy()
            wide["Date"] = wide["Date"].dt.strftime("%Y-%m-%d")
            wide["Actual"] = frame[TARGET].to_numpy()
        wide[col] = np.round(pred, 4)
        wide.to_csv(path, index=False)

    row = summarise(name, stage, res, train, test, config)
    path = R3_TABLE_DIR / "r3_all_runs.csv"
    runs = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(runs):
        runs = runs[~((runs["Model"] == name) & (runs["Stage"] == stage))]
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    runs.to_csv(path, index=False)
    print(f"  {name:<22s} [{stage:<17s}] CV MAE {row['CV_MAE_mean']:.3f} +/- {row['CV_MAE_std']:.3f} | "
          f"test MAE {row['Test_MAE']:.3f}  RMSE {row['Test_RMSE']:.3f}  R2 {row['Test_R2']:.4f}")
    return row
