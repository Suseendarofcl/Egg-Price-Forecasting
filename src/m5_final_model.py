"""
m5_final_model.py
-----------------
Review 3, step 5 - Final Model Selection and deployment artefacts.

Selection rule (fixed before looking at the test set):
    the final model is the tuned candidate with the lowest mean 5-fold
    cross-validated MAE; the hold-out test set is used only to confirm it.

Then:
  * explains the model (permutation importance on the test set)
  * measures how its error grows with the forecast horizon (1 to 14 days)
  * refits it on ALL available data and saves it for the forecasting app

Outputs: models/final_model.joblib, models/model_card.json,
         outputs/tables_review3/r3_feature_importance.csv, r3_horizon_mae.csv
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from forecast import FINAL_MODEL, MODEL_CARD, horizon_backtest, load_history, single_thread
from m4_evaluate_compare import INK, MUTED, _save, _style
from model_zoo import MODEL_COLORS, split_frames
from modeling import FEATURES, MODEL_DIR, R3_TABLE_DIR, SEED, TARGET, load_model_data
from utils import banner, step

TABULAR = {"Ridge Regression": "tuned_ridge.joblib", "Random Forest": "tuned_random_forest.joblib",
           "LightGBM": "tuned_lightgbm.joblib"}


def main() -> dict:
    banner("REVIEW 3 / STEP 5 - FINAL MODEL SELECTION")
    _style()
    comp = pd.read_csv(R3_TABLE_DIR / "r3_model_comparison.csv")
    cand = comp[comp["Model"] != "Naive (persistence)"].sort_values("CV_MAE").reset_index(drop=True)
    final = cand.iloc[0]["Model"]
    if final not in TABULAR:                      # keep the app deployable from a single file
        alt = cand[cand["Model"].isin(TABULAR)].iloc[0]["Model"]
        step(f"{final} has the lowest CV MAE but is not a single-file model; deploying {alt}")
        final = alt
    row = comp.set_index("Model").loc[final]
    naive = comp.set_index("Model").loc["Naive (persistence)"]
    step(f"FINAL MODEL: {final}  (CV MAE {row['CV_MAE']:.3f}, test MAE {row['Test_MAE']:.3f}, "
         f"RMSE {row['Test_RMSE']:.3f}, R2 {row['Test_R2']:.4f})")

    df = load_model_data()
    train, test = split_frames(df)
    model = single_thread(joblib.load(MODEL_DIR / TABULAR[final]))   # fitted on the training period

    # ---- explainability: permutation importance on the unseen test period ---------------
    pi = permutation_importance(model, test[FEATURES], test[TARGET], n_repeats=20,
                                random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=-1)
    imp = pd.DataFrame({"Feature": FEATURES, "MAE_increase_when_shuffled": pi.importances_mean,
                        "Std": pi.importances_std})
    inner = model.estimator_
    if hasattr(inner, "feature_importances_"):
        imp["Model_importance"] = inner.feature_importances_
    elif hasattr(inner, "named_steps"):
        imp["Model_importance"] = np.abs(inner.named_steps["ridge"].coef_)
    imp = imp.sort_values("MAE_increase_when_shuffled", ascending=False).reset_index(drop=True)
    imp.round(5).to_csv(R3_TABLE_DIR / "r3_feature_importance.csv", index=False)
    print(imp.head(8).round(4).to_string(index=False))

    top = imp.sort_values("Model_importance", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(top["Feature"], top["Model_importance"], color=MODEL_COLORS[final], height=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8, color=INK)
    ax.set(title=f"What drives the predicted day-on-day change - {final}",
           xlabel="Model importance (share of total)")
    ax.set_xlim(0, top["Model_importance"].max() * 1.15)
    ax.grid(axis="y", visible=False)
    _save(fig, "r3_fig09_feature_importance.png")

    # ---- forecast horizon analysis (recursive, exogenous drivers carried forward) -------
    history = load_history()
    bt = horizon_backtest(model, history, test["Date"].min(), max_h=14, step_days=3)
    hz = bt.groupby("Horizon")[["AE_model", "AE_naive"]].mean().reset_index()
    hz.columns = ["Horizon_days", "MAE_final_model", "MAE_naive"]
    hz["Skill_vs_naive_%"] = 100 * (1 - hz["MAE_final_model"] / hz["MAE_naive"])
    hz["Forecast_origins"] = bt["Origin"].nunique() * bt["Zone"].nunique()
    hz.round(3).to_csv(R3_TABLE_DIR / "r3_horizon_mae.csv", index=False)
    print(hz.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(hz["Horizon_days"], hz["MAE_naive"], marker="o", ms=5, lw=1.8,
            color=MODEL_COLORS["Naive (persistence)"], label="Naive (persistence)")
    ax.plot(hz["Horizon_days"], hz["MAE_final_model"], marker="o", ms=5, lw=1.8,
            color=MODEL_COLORS[final], label=final)
    ax.set(title="Forecast error by horizon (recursive forecasts in the test period)",
           xlabel="Days ahead", ylabel="MAE (INR / 100 eggs)", xticks=hz["Horizon_days"])
    ax.set_ylim(0, hz[["MAE_naive", "MAE_final_model"]].max().max() * 1.15)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "r3_fig10_horizon_mae.png")

    # ---- refit on all data and save for the app ----------------------------------------
    full = pd.concat([train, test], ignore_index=True)
    deployed = clone(model).fit(full[FEATURES], full[TARGET])
    joblib.dump(deployed, FINAL_MODEL)
    resid = (model.predict(test[FEATURES]) - test[TARGET]).to_numpy()
    card = {
        "final_model": final,
        "selection_rule": "lowest mean 5-fold expanding-window CV MAE among tuned candidates",
        "configuration": pd.read_csv(R3_TABLE_DIR / "r3_best_params.csv").set_index("Model")
                           .at[final, "Best_Configuration"],
        "cv_mae": float(row["CV_MAE"]), "cv_mae_std": float(row["CV_MAE_std"]),
        "test_metrics": {"MAE": float(row["Test_MAE"]), "MSE": float(row["Test_MSE"]),
                         "RMSE": float(row["Test_RMSE"]), "R2": float(row["Test_R2"]),
                         "R2_within_zone": float(row["Test_R2_within_zone"]),
                         "MAPE_%": float(row["Test_MAPE_%"])},
        "naive_test_mae": float(naive["Test_MAE"]),
        "skill_vs_naive_%": float(row["Test_skill_vs_naive_%"]),
        "residual_q10": float(np.quantile(resid, 0.10)), "residual_q90": float(np.quantile(resid, 0.90)),
        "trained_on": f"{full['Date'].min().date()} to {full['Date'].max().date()} "
                      f"({len(full):,} zone-days)",
        "features": FEATURES,
        "horizon_mae": {int(r.Horizon_days): round(float(r.MAE_final_model), 3)
                        for r in hz.itertuples()},
    }
    MODEL_CARD.write_text(json.dumps(card, indent=2), encoding="utf-8")
    step(f"saved: models/{FINAL_MODEL.name} (refit on all {len(full):,} rows) and models/{MODEL_CARD.name}")
    return card


if __name__ == "__main__":
    main()
