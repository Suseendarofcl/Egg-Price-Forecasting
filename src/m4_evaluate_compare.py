"""
m4_evaluate_compare.py
----------------------
Review 3, step 4 - Model Evaluation and Performance Comparison.

Reads the stored predictions of every (model, stage) run and produces the
comparison tables and figures used in the technical report:

  regression metrics ...... MAE, MSE, RMSE, R2, MAPE, within-zone R2
  skill vs persistence .... % MAE reduction over the naive benchmark
  robustness .............. per-zone MAE, outbreak vs normal days, error percentiles
  significance ............ Diebold-Mariano test of the best model against each other model
  optimisation ............ default vs stationary target vs tuned
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from config import INTEGRATED, ZONES
from model_zoo import MODEL_COLORS, MODEL_ORDER
from modeling import (MODEL_DIR, PRED_DIR, R3_FIG_DIR, R3_TABLE_DIR, date_cv_splits,
                      load_model_data, regression_metrics)
from utils import banner, set_plot_style, step

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
STAGE_COLORS = {"Default": "#9ec5f4", "Stationary target": "#5598e7", "Tuned": "#184f95"}
SHORT = {"Naive (persistence)": "Naive", "Ridge Regression": "Ridge", "Random Forest": "Random\nForest"}


def _style() -> None:
    set_plot_style()
    plt.rcParams.update({"axes.edgecolor": GRID, "grid.color": GRID, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 10,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name: str) -> None:
    fig.savefig(R3_FIG_DIR / name, facecolor="white")
    plt.close(fig)
    step(f"figure saved: outputs/figures_review3/{name}")


def final_stage(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per model: its tuned run (the naive benchmark has only a default run)."""
    rows = []
    for m in MODEL_ORDER:
        r = runs[runs["Model"] == m]
        if r.empty:
            continue
        t = r[r["Stage"] == "Tuned"]
        rows.append((t if len(t) else r[r["Stage"] == "Default"]).iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def dm_test(e_best: pd.Series, e_other: pd.Series, dates: pd.Series) -> tuple[float, float, float]:
    """Diebold-Mariano test on the daily mean absolute-error differential (other - best)."""
    d = (e_other.abs() - e_best.abs()).groupby(dates.values).mean().to_numpy()
    n = len(d)
    lag = int(np.floor(n ** (1 / 3)))
    dc = d - d.mean()
    var = np.sum(dc ** 2) / n
    for k in range(1, lag + 1):                      # Newey-West long-run variance
        var += 2 * (1 - k / (lag + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(d.mean()), float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def main() -> dict:
    banner("REVIEW 3 / STEP 4 - MODEL EVALUATION AND PERFORMANCE COMPARISON")
    _style()
    runs = pd.read_csv(R3_TABLE_DIR / "r3_all_runs.csv")
    test = pd.read_csv(PRED_DIR / "test_predictions.csv", parse_dates=["Date"])
    cvp = pd.read_csv(PRED_DIR / "cv_predictions.csv", parse_dates=["Date"])
    fin = final_stage(runs)
    col = {r.Model: f"{r.Model} [{r.Stage}]" for r in fin.itertuples()}
    models = list(fin["Model"])

    # ---- Table: model comparison -------------------------------------------------------
    naive_mae = fin.loc[fin["Model"] == "Naive (persistence)", "Test_MAE"].iloc[0]
    naive_cv = fin.loc[fin["Model"] == "Naive (persistence)", "CV_MAE_mean"].iloc[0]
    comp = pd.DataFrame({
        "Model": fin["Model"],
        "CV_MAE": fin["CV_MAE_mean"], "CV_MAE_std": fin["CV_MAE_std"], "CV_RMSE": fin["CV_RMSE_mean"],
        "Test_MAE": fin["Test_MAE"], "Test_MSE": fin["Test_MSE"], "Test_RMSE": fin["Test_RMSE"],
        "Test_R2": fin["Test_R2"], "Test_R2_within_zone": fin["Test_R2_within_zone"],
        "Test_MAPE_%": fin["Test_MAPE_%"],
        "CV_skill_vs_naive_%": 100 * (1 - fin["CV_MAE_mean"] / naive_cv),
        "Test_skill_vs_naive_%": 100 * (1 - fin["Test_MAE"] / naive_mae),
        "Train_MAE": fin["Train_MAE"], "Fit_seconds": fin["Fit_seconds"],
    })
    comp["CV_rank"] = comp["CV_MAE"].rank().astype(int)
    comp["Test_rank"] = comp["Test_MAE"].rank().astype(int)
    comp.round(4).to_csv(R3_TABLE_DIR / "r3_model_comparison.csv", index=False)
    print(comp.round(3).to_string(index=False))

    best = comp.sort_values("CV_MAE").iloc[0]["Model"]
    step(f"lowest cross-validated MAE: {best}")

    # ---- Table: default vs optimised ---------------------------------------------------
    rows = []
    for m in models[1:]:
        r = runs[runs["Model"] == m].set_index("Stage")
        row = {"Model": m}
        for s in ("Default", "Stationary target", "Tuned"):
            row[f"{s} CV_MAE"] = r.at[s, "CV_MAE_mean"] if s in r.index else np.nan
            row[f"{s} Test_MAE"] = r.at[s, "Test_MAE"] if s in r.index else np.nan
            row[f"{s} Test_RMSE"] = r.at[s, "Test_RMSE"] if s in r.index else np.nan
        row["CV_MAE_change_%"] = 100 * (row["Tuned CV_MAE"] / row["Default CV_MAE"] - 1)
        row["Test_MAE_change_%"] = 100 * (row["Tuned Test_MAE"] / row["Default Test_MAE"] - 1)
        rows.append(row)
    opt = pd.DataFrame(rows)
    opt.round(4).to_csv(R3_TABLE_DIR / "r3_default_vs_tuned.csv", index=False)

    # ---- Table: MAE by zone, outbreak vs normal, error percentiles, DM test -----------
    err = {m: test[col[m]] - test["Actual"] for m in models}
    byzone = pd.DataFrame({m: err[m].abs().groupby(test["Zone"]).mean() for m in models}).T[ZONES]
    byzone["All zones"] = [err[m].abs().mean() for m in models]
    byzone.round(3).to_csv(R3_TABLE_DIR / "r3_mae_by_zone.csv", index_label="Model")

    flu = pd.read_csv(INTEGRATED, parse_dates=["Date"])[["Date", "Zone", "Bird_Flu"]]
    tflu = test[["Date", "Zone"]].merge(flu, on=["Date", "Zone"], how="left")["Bird_Flu"].to_numpy()
    shock = pd.DataFrame({
        "Model": models,
        "MAE_normal_days": [err[m].abs()[tflu == 0].mean() for m in models],
        "MAE_outbreak_days": [err[m].abs()[tflu == 1].mean() for m in models],
    })
    shock["Outbreak_rows"] = int((tflu == 1).sum())
    shock["Ratio"] = shock["MAE_outbreak_days"] / shock["MAE_normal_days"]
    shock.round(3).to_csv(R3_TABLE_DIR / "r3_outbreak_vs_normal.csv", index=False)

    pct = pd.DataFrame({
        "Model": models,
        "Median_AE": [err[m].abs().median() for m in models],
        "P90_AE": [err[m].abs().quantile(0.90) for m in models],
        "P95_AE": [err[m].abs().quantile(0.95) for m in models],
        "Within_5_INR_%": [100 * (err[m].abs() <= 5).mean() for m in models],
        "Within_10_INR_%": [100 * (err[m].abs() <= 10).mean() for m in models],
        "Mean_error_bias": [err[m].mean() for m in models],
    })
    pct.round(3).to_csv(R3_TABLE_DIR / "r3_error_distribution.csv", index=False)

    dm = []
    for m in models:
        if m == best:
            continue
        diff, stat, p = dm_test(err[best], err[m], test["Date"])
        dm.append({"Best_model": best, "Compared_with": m, "Mean_daily_MAE_gap": diff,
                   "DM_statistic": stat, "p_value": p,
                   "Verdict": "significantly better (5%)" if (p < 0.05 and diff > 0) else
                              ("significantly worse (5%)" if p < 0.05 else "no significant difference")})
    dm = pd.DataFrame(dm)
    dm.round(4).to_csv(R3_TABLE_DIR / "r3_dm_test.csv", index=False)
    print(dm.round(4).to_string(index=False))

    # =========================== FIGURES ===============================================
    df = load_model_data()
    train = df[df["Split"] == "train"].sort_values(["Date", "Zone"]).reset_index(drop=True)

    # Fig 1 - validation design
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    folds = date_cv_splits(train["Date"])
    for i, (tr, va) in enumerate(folds):
        y = len(folds) - i
        d = train["Date"]
        ax.barh(y, (d.iloc[tr].max() - d.iloc[tr].min()).days + 1, left=d.iloc[tr].min(),
                color="#9ec5f4", height=0.6)
        ax.barh(y, (d.iloc[va].max() - d.iloc[va].min()).days + 1, left=d.iloc[va].min(),
                color="#184f95", height=0.6)
    te = df[df["Split"] == "test"]["Date"]
    ax.barh(0, (train["Date"].max() - train["Date"].min()).days + 1, left=train["Date"].min(),
            color="#9ec5f4", height=0.6, label="Training")
    ax.barh(0, 0, left=train["Date"].min(), color="#184f95", height=0.6, label="Validation (CV)")
    ax.barh(0, (te.max() - te.min()).days + 1, left=te.min(), color="#eb6834", height=0.6,
            label="Hold-out test")
    ax.set_yticks(range(len(folds) + 1))
    ax.set_yticklabels(["Final fit"] + [f"Fold {k}" for k in range(len(folds), 0, -1)])
    ax.xaxis_date()
    ax.grid(axis="y", visible=False)
    ax.set_title("Validation design: 5-fold expanding-window CV + chronological hold-out")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    _save(fig, "r3_fig01_validation_design.png")

    # Fig 2 - test MAE / RMSE
    order = comp.sort_values("Test_MAE")["Model"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, title in zip(axes, ("Test_MAE", "Test_RMSE"), ("MAE", "RMSE")):
        v = comp.set_index("Model").loc[order, metric]
        bars = ax.barh([m for m in order][::-1], v.values[::-1],
                       color=[MODEL_COLORS[m] for m in order][::-1], height=0.62)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9, color=INK)
        ax.set_xlim(0, v.max() * 1.14)
        ax.set_title(f"Hold-out test {title} (INR / 100 eggs)")
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    _save(fig, "r3_fig02_test_mae_rmse.png")

    # Fig 3 - CV vs test
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(models))
    c = comp.set_index("Model")
    ax.errorbar(x - 0.12, c.loc[models, "CV_MAE"], yerr=c.loc[models, "CV_MAE_std"], fmt="o",
                color="#184f95", capsize=4, markersize=7, label="5-fold CV MAE (mean, +/- 1 s.d.)")
    ax.scatter(x + 0.12, c.loc[models, "Test_MAE"], marker="D", s=52, color="#eb6834",
               label="Hold-out test MAE", zorder=3)
    ax.axhline(naive_mae, color=MUTED, lw=1, ls="--")
    ax.text(1.42, naive_mae, "naive benchmark (test)", va="bottom", ha="center", fontsize=8,
            color=MUTED)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(m, m) for m in models])
    ax.set_ylabel("MAE (INR / 100 eggs)")
    ax.set_title("Cross-validation vs hold-out test error (tuned models)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "r3_fig03_cv_vs_test.png")

    # Fig 4 - default vs optimised
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    ms = models[1:]
    top = max(opt[[f"{s_} {k}" for s_ in STAGE_COLORS for k in ("CV_MAE", "Test_MAE")]].max())
    for ax, key, title in zip(axes, ("CV_MAE", "Test_MAE"), ("5-fold CV MAE", "Hold-out test MAE")):
        w = 0.26
        for j, s_ in enumerate(("Default", "Stationary target", "Tuned")):
            vals = opt[f"{s_} {key}"].to_numpy()
            pos = np.arange(len(ms)) + (j - 1) * w
            ax.bar(pos, np.nan_to_num(vals), w * 0.9, color=STAGE_COLORS[s_], label=s_)
            for p_, v_ in zip(pos, vals):
                if not np.isnan(v_):
                    ax.text(p_, v_ + 0.05, f"{v_:.2f}", ha="center", va="bottom", fontsize=7.5,
                            color=INK, rotation=90)
        ax.axhline(naive_cv if key == "CV_MAE" else naive_mae, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_xticks(np.arange(len(ms)))
        ax.set_xticklabels([SHORT.get(m, m) for m in ms])
        ax.set_title(title)
        ax.set_ylim(4.5, top + 0.55)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (INR / 100 eggs)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, ncol=3, loc="lower center")
    fig.suptitle("Before and after optimisation (dashed line = naive benchmark; axis starts at 4.5)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, "r3_fig04_default_vs_tuned.png")

    # Fig 5 - actual vs predicted (best model), small multiples
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, z in zip(axes.ravel(), ZONES):
        t = test[test["Zone"] == z]
        ax.plot(t["Date"], t["Actual"], color=INK, lw=1.1, label="Actual")
        ax.plot(t["Date"], t[col[best]], color=MODEL_COLORS[best], lw=1.4, label=f"{best} forecast")
        ax.set_title(f"{z}  (MAE {np.abs(t[col[best]] - t['Actual']).mean():.2f})", fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, ncol=2, loc="lower center")
    fig.suptitle(f"Next-day forecasts vs actual prices on the hold-out test period - {best}",
                 fontsize=12, fontweight="bold")
    fig.supylabel("Egg price (INR / 100 eggs)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "r3_fig05_actual_vs_predicted.png")

    # Fig 6 - residual diagnostics (best model)
    e = err[best]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(test["Actual"], test[col[best]], s=9, alpha=0.5, color=MODEL_COLORS[best],
                    edgecolor="none")
    lim = [test["Actual"].min() - 5, test["Actual"].max() + 5]
    axes[0].plot(lim, lim, color=INK, lw=1)
    axes[0].set(title="Predicted vs actual", xlabel="Actual price", ylabel="Predicted price")
    sns.histplot(e, bins=40, color=MODEL_COLORS[best], ax=axes[1], edgecolor="white")
    axes[1].axvline(0, color=INK, lw=1)
    axes[1].set(title=f"Residual distribution (mean {e.mean():+.2f}, s.d. {e.std():.2f})",
                xlabel="Forecast error (INR)", ylabel="Count")
    daily = e.abs().groupby(test["Date"]).mean()
    axes[2].plot(daily.index, daily.values, color=MODEL_COLORS[best], lw=1.2)
    axes[2].set(title="Mean absolute error per day (6 zones)", ylabel="MAE (INR)")
    axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle(f"Residual diagnostics on the hold-out test set - {best}", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "r3_fig06_residual_diagnostics.png")

    # Fig 7 - MAE by zone heatmap
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.heatmap(byzone, annot=True, fmt=".2f", cmap="Blues", linewidths=2, linecolor="white",
                cbar_kws={"label": "MAE (INR / 100 eggs)"}, ax=ax, annot_kws={"fontsize": 9})
    ax.set(title="Hold-out test MAE by model and zone", xlabel="", ylabel="")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, "r3_fig07_mae_by_zone.png")

    # Fig 8 - Ridge validation curve + GRU learning curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    rs = pd.read_csv(R3_TABLE_DIR / "r3_search_ridge.csv")
    for (lab, g), c_ in zip(rs.groupby("offset", sort=False), ("#2a78d6", "#eb6834", "#1baf7a")):
        g = g.sort_values("ridge__alpha")
        axes[0].plot(g["ridge__alpha"], g["CV_MAE"], marker="o", ms=4, lw=1.6, color=c_,
                     label=f"target = {lab}")
    axes[0].set_xscale("log")
    axes[0].set_ylim(5.4, 6.6)
    axes[0].text(0.98, 0.04, "price-level target rises to "
                 f"{rs.loc[rs['offset'] == 'price level', 'CV_MAE'].max():.1f} at the largest alpha (off scale)",
                 transform=axes[0].transAxes, ha="right", fontsize=7.5, color=MUTED)
    axes[0].set(title="Ridge: CV MAE across the search grid", xlabel="alpha (regularisation strength)",
                ylabel="5-fold CV MAE (INR)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    gpath = MODEL_DIR / "cache" / "gru_tuned.json"
    if gpath.exists():
        h = json.loads(gpath.read_text(encoding="utf-8"))["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[1].plot(ep, h["loss"], color="#2a78d6", lw=1.8, label="Training loss")
        axes[1].plot(ep, h["val_loss"], color="#eb6834", lw=1.8, label="Validation loss")
        axes[1].axvline(h["best_epoch"], color=MUTED, lw=1, ls="--")
        axes[1].text(h["best_epoch"] - 0.8, max(h["val_loss"]), "best epoch\n(weights restored)",
                     fontsize=8, color=MUTED, va="top", ha="right")
        axes[1].set(title="GRU learning curve (tuned configuration)", xlabel="Epoch",
                    ylabel="MAE loss (scaled units)")
        axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, 1.0))
    fig.tight_layout()
    _save(fig, "r3_fig08_tuning_curves.png")

    return {"best": best, "comparison": comp}


if __name__ == "__main__":
    main()
