"""
m3_tune_models.py
-----------------
Review 3, step 3 - Hyperparameter Tuning and Model Optimisation.

Two optimisation moves, both judged ONLY on cross-validation inside the
training period (the hold-out test set is never used to choose anything):

  A. Target formulation - instead of the price level, let the model learn a
     stationary target (change from yesterday, or deviation from the 7-day
     average). This removes the upward trend that tree models cannot
     extrapolate.
  B. Hyperparameter search
       Ridge ........... GridSearchCV       (13 alphas x 3 target formulations)
       Random Forest ... RandomizedSearchCV (20 candidates)
       LightGBM ........ RandomizedSearchCV (40 candidates)
       SARIMAX ......... (p,d,q) order search per zone on the latest validation block
       GRU ............. grid over units x dropout on a validation split (early stopping)

Outputs: outputs/tables_review3/r3_best_params.csv, r3_search_*.csv, updated r3_all_runs.csv
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from config import INTEGRATED, ZONES
from m2_train_models import CACHE, DEFAULT_GRU, gru_result
from model_zoo import (make_lgbm, make_rf, make_ridge, record, run_sarimax, run_tabular,
                       sarimax_predict, split_frames)
from modeling import FEATURES, MODEL_DIR, R3_TABLE_DIR, SEED, TARGET, date_cv_splits, load_model_data
from utils import banner, step

OFFSETS = [None, "Price_lag1", "Rolling_mean_7"]
OFFSET_LABEL = {None: "price level", "Price_lag1": "change from yesterday",
                "Rolling_mean_7": "deviation from 7-day mean", "None": "price level"}
SARIMAX_GRID = [(1, 0, 0), (1, 0, 1), (2, 0, 1), (0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 1, 2)]
GRU_GRID = [dict(units=u, dropout=d) for u in (16, 32, 64) for d in (0.0, 0.2)]


def _search_table(search, name: str) -> pd.DataFrame:
    r = pd.DataFrame(search.cv_results_)
    keep = [c for c in r.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score",
                                                              "rank_test_score"]
    r = r[keep].rename(columns={"mean_test_score": "CV_MAE", "std_test_score": "CV_MAE_std",
                                "rank_test_score": "Rank"})
    r["CV_MAE"] = -r["CV_MAE"]
    r.columns = [c.replace("param_estimator__", "").replace("param_", "") for c in r.columns]
    if "offset" in r.columns:
        r["offset"] = [OFFSET_LABEL[None] if pd.isna(v) else OFFSET_LABEL.get(v, v)
                       for v in r["offset"]]
    r = r.sort_values("Rank").reset_index(drop=True)
    r.round(4).to_csv(R3_TABLE_DIR / f"r3_search_{name}.csv", index=False)
    return r


def tune_ridge(train, cv):
    grid = {"estimator__ridge__alpha": list(np.logspace(-2, 4, 13)), "offset": OFFSETS}
    s = GridSearchCV(make_ridge(), grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1)
    s.fit(train[FEATURES], train[TARGET])
    return s


def tune_rf(train, cv):
    dist = {"estimator__max_depth": [4, 6, 8, 12, None],
            "estimator__min_samples_leaf": [1, 3, 5, 10, 20, 40],
            "estimator__max_features": [0.3, 0.5, 0.7, 1.0],
            "estimator__n_estimators": [200, 300],
            "offset": OFFSETS}
    s = RandomizedSearchCV(make_rf(n_jobs=1), dist, n_iter=20, scoring="neg_mean_absolute_error",
                           cv=cv, random_state=SEED, n_jobs=-1)
    s.fit(train[FEATURES], train[TARGET])
    return s


def tune_lgbm(train, cv):
    dist = {"estimator__num_leaves": randint(4, 48),
            "estimator__learning_rate": loguniform(0.01, 0.2),
            "estimator__n_estimators": randint(100, 600),
            "estimator__min_child_samples": randint(10, 80),
            "estimator__subsample": uniform(0.6, 0.4),
            "estimator__subsample_freq": [1],
            "estimator__colsample_bytree": uniform(0.5, 0.5),
            "estimator__reg_lambda": loguniform(0.01, 30),
            "offset": OFFSETS}
    s = RandomizedSearchCV(make_lgbm(), dist, n_iter=40, scoring="neg_mean_absolute_error",
                           cv=cv, random_state=SEED, n_jobs=-1)
    s.fit(train[FEATURES], train[TARGET])
    return s


def tune_sarimax(df, train):
    """Pick (p,d,q) per zone by one-step MAE on the most recent validation block (CV fold 5)."""
    tr, va = date_cv_splits(train["Date"])[-1]
    tr_end, va_end = train["Date"].iloc[tr].max(), train["Date"].iloc[va].max()
    actual = train.iloc[va][["Date", "Zone", TARGET]]
    rows = []
    for order in SARIMAX_GRID:
        p = sarimax_predict(df, tr_end, va_end, {z: order for z in ZONES})
        m = actual.merge(p, on=["Date", "Zone"])
        m["AE"] = (m[TARGET] - m["Pred"]).abs()
        for zone, v in m.groupby("Zone")["AE"].mean().items():
            rows.append({"Zone": zone, "Order": str(order), "Validation_MAE": v})
    tab = pd.DataFrame(rows)
    wide = tab.pivot(index="Order", columns="Zone", values="Validation_MAE")[ZONES]
    wide = wide.loc[[str(o) for o in SARIMAX_GRID]]
    wide.round(3).to_csv(R3_TABLE_DIR / "r3_search_sarimax.csv")
    best = {z: eval(wide[z].idxmin()) for z in ZONES}  # noqa: S307 - strings we just wrote
    return best, wide


def tune_gru(panel, train, test, retrain: bool):
    """Grid over units x dropout; the winner is the config with the lowest validation MAE."""
    import gru_model as G
    path = CACHE / "gru_grid.json"
    if (retrain or not path.exists()) and G.tensorflow_available():
        rows = []
        for cfg in GRU_GRID:
            full = {**DEFAULT_GRU, **cfg}
            _, h, _ = G.fit_predict(panel, train["Date"].max(), test["Date"].min(),
                                    test["Date"].max(), train["Date"].min(), **full)
            rows.append({**cfg, "Validation_MAE": h["val_mae_inr"], "Best_epoch": h["best_epoch"],
                         "Parameters": h["n_params"]})
            step(f"GRU grid {cfg}: validation MAE {h['val_mae_inr']:.3f}")
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    if not path.exists():
        return None, None
    grid = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    grid = grid.sort_values("Validation_MAE").reset_index(drop=True)
    grid.round(4).to_csv(R3_TABLE_DIR / "r3_search_gru.csv", index=False)
    b = grid.iloc[0]
    return {**DEFAULT_GRU, "units": int(b["units"]), "dropout": float(b["dropout"])}, grid


def _fmt(params: dict) -> str:
    out = []
    for k, v in params.items():
        k = k.replace("estimator__ridge__", "").replace("estimator__", "")
        if k == "offset":
            out.append(f"target = {OFFSET_LABEL[v]}")
        elif k == "max_features":
            out.append(f"max_features = {v:g} of the features per split" if v < 1
                       else "max_features = all features")
        elif k != "subsample_freq":
            out.append(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}")
    return ", ".join(out)


def main(retrain_gru: bool = False) -> None:
    banner("REVIEW 3 / STEP 3 - HYPERPARAMETER TUNING AND MODEL OPTIMISATION")
    df = load_model_data()
    train, test = split_frames(df)
    panel = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    cv = date_cv_splits(train["Date"])
    best_rows = []

    # A. target formulation only (default hyperparameters, stationary target) ------------
    stage = "Stationary target"
    record("Ridge Regression", stage, run_tabular(make_ridge(1.0, "Price_lag1"), train, test),
           train, test, "alpha = 1.0, target = change from yesterday")
    record("Random Forest", stage, run_tabular(make_rf("Price_lag1"), train, test), train, test,
           "default trees, target = change from yesterday")
    record("LightGBM", stage, run_tabular(make_lgbm("Price_lag1"), train, test), train, test,
           "default trees, target = change from yesterday")

    # B. hyperparameter search ---------------------------------------------------------
    stage = "Tuned"
    for name, tuner, tag, method in (
            ("Ridge Regression", tune_ridge, "ridge", "GridSearchCV (39 candidates x 5 folds)"),
            ("Random Forest", tune_rf, "random_forest", "RandomizedSearchCV (20 candidates x 5 folds)"),
            ("LightGBM", tune_lgbm, "lightgbm", "RandomizedSearchCV (40 candidates x 5 folds)")):
        t0 = time.time()
        s = tuner(train, cv)
        step(f"{name}: search finished in {time.time() - t0:.0f}s, best CV MAE {-s.best_score_:.3f}")
        _search_table(s, tag)
        cfg = _fmt(s.best_params_)
        res = run_tabular(s.best_estimator_, train, test)
        record(name, stage, res, train, test, cfg)
        joblib.dump(res["model"], MODEL_DIR / f"tuned_{tag}.joblib")   # fitted on the training period
        best_rows.append({"Model": name, "Search_Method": method, "Best_Configuration": cfg})

    orders, _ = tune_sarimax(df, train)
    cfg = "; ".join(f"{z} {orders[z]}" for z in ZONES)
    record("SARIMAX", stage, run_sarimax(df, train, test, orders), train, test, cfg)
    best_rows.append({"Model": "SARIMAX", "Search_Method": "order grid (7 candidates) per zone, "
                      "latest validation block", "Best_Configuration": cfg})

    gru_cfg, _ = tune_gru(panel, train, test, retrain_gru)
    if gru_cfg is not None:
        res = gru_result("tuned", gru_cfg, panel, train, test, retrain_gru)
        if res is not None:
            cfg = (f"window = {gru_cfg['window']}, units = {gru_cfg['units']}, "
                   f"dropout = {gru_cfg['dropout']}")
            record("GRU", stage, res, train, test, cfg)
            best_rows.append({"Model": "GRU", "Search_Method": "grid (6 candidates), validation "
                              "split + early stopping", "Best_Configuration": cfg})

    pd.DataFrame(best_rows).to_csv(R3_TABLE_DIR / "r3_best_params.csv", index=False)
    step("saved: outputs/tables_review3/r3_best_params.csv and r3_search_*.csv")


if __name__ == "__main__":
    import sys
    main(retrain_gru="--retrain-gru" in sys.argv)
