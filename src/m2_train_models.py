"""
m2_train_models.py
------------------
Review 3, step 2 - Model Development (default configurations).

Trains the six candidates with their out-of-the-box settings on the price
LEVEL, exactly as the Review-2 feature set suggests, and validates each one
two ways:
  * 5-fold expanding-window cross-validation inside the training period
  * a final chronological hold-out test on the last 20% of the timeline

Outputs: outputs/predictions/*.csv, outputs/tables_review3/r3_all_runs.csv
"""

from __future__ import annotations

import pandas as pd

from config import INTEGRATED, ZONES
from model_zoo import (NaiveModel, load_cached, make_lgbm, make_rf, make_ridge, record,
                       run_gru, run_sarimax, run_tabular, save_cached, split_frames)
from modeling import MODEL_DIR, PRED_DIR, R3_TABLE_DIR, load_model_data
from utils import banner, step

CACHE = MODEL_DIR / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

DEFAULT_SARIMAX_ORDER = (1, 0, 0)
DEFAULT_GRU = dict(window=30, units=32, dropout=0.0, lr=1e-3)


def gru_result(tag: str, cfg: dict, panel, train, test, retrain: bool):
    """Train the GRU (needs TensorFlow) or fall back to the cached run shipped with the project."""
    import gru_model as G
    path = CACHE / f"gru_{tag}.json"
    if retrain or not path.exists():
        if not G.tensorflow_available():
            step("GRU skipped: TensorFlow is not installed and no cached run was found")
            return None
        step(f"training GRU ({tag}) with TensorFlow - about a minute ...")
        res = run_gru(panel, train, test, cfg)
        save_cached(res, path)
        return res
    step(f"GRU ({tag}): using cached run models/cache/{path.name} "
         "(pass --retrain-gru to train it again)")
    return load_cached(path)


def main(retrain_gru: bool = False) -> None:
    banner("REVIEW 3 / STEP 2 - MODEL DEVELOPMENT (default configurations)")
    for f in ("test_predictions.csv", "cv_predictions.csv"):
        (PRED_DIR / f).unlink(missing_ok=True)
    (R3_TABLE_DIR / "r3_all_runs.csv").unlink(missing_ok=True)

    df = load_model_data()
    train, test = split_frames(df)
    panel = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    stage = "Default"

    record("Naive (persistence)", stage, run_tabular(NaiveModel(), train, test), train, test,
           "forecast = yesterday's price")
    record("Ridge Regression", stage, run_tabular(make_ridge(alpha=1.0), train, test), train, test,
           "alpha = 1.0, price level target")
    record("SARIMAX", stage,
           run_sarimax(df, train, test, {z: DEFAULT_SARIMAX_ORDER for z in ZONES}), train, test,
           "ARIMA(1,0,0) + constant + exogenous, per zone")
    record("Random Forest", stage, run_tabular(make_rf(), train, test), train, test,
           "200 trees, unlimited depth, price level target")
    record("LightGBM", stage, run_tabular(make_lgbm(), train, test), train, test,
           "100 trees, 31 leaves, learning rate 0.1, price level target")
    res = gru_result("default", DEFAULT_GRU, panel, train, test, retrain_gru)
    if res is not None:
        record("GRU", stage, res, train, test, "30-day window, 32 units, no dropout")


if __name__ == "__main__":
    import sys
    main(retrain_gru="--retrain-gru" in sys.argv)
