"""
s5_eda.py
---------
Section 5 - Exploratory Data Analysis.

Produces the descriptive-statistics and correlation tables and the ten
figures referenced in the Review-2 report:

  Fig 1  Distribution of egg price (all zones, all dates)
  Fig 2  Egg price spread by zone (box plot, ordered by mean)
  Fig 3  Average egg price by zone
  Fig 4  Average egg price by calendar month (raw, not trend-adjusted)
  Fig 5  Maize (feed) price vs egg price, coloured by zone
  Fig 6  Correlation heatmap
  Fig 7  Zone-wise egg price trend
  Fig 8  30-day rolling volatility - Namakkal
  Fig 9  Additive seasonal decomposition - Namakkal
  Fig 10 ACF and PACF - Namakkal
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

from config import (
    ACCENT,
    ACCENT_2,
    FIG_DIR,
    INTEGRATED,
    RAW_BIRD_FLU,
    REPORT_DIR,
    SUBSET_NAMAKKAL,
    ZONE_COLORS,
)
from utils import banner, load_events, rounded, save_table, set_plot_style, step

NUMERIC = ["Egg_Price", "Maize_Price", "Diesel_Price", "Temperature", "Humidity", "Bird_Flu"]
PRICE_LABEL = "Egg Price (INR / 100 eggs)"


def _save(fig, name: str, caption: str, figs: list) -> None:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    figs.append((name, caption))
    step(f"figure saved: outputs/figures/{name}")


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Egg_Price", "Maize_Price", "Diesel_Price", "Temperature", "Humidity"]
    d = df[cols].describe().T.reset_index().rename(columns={"index": "Column"})
    d.columns = ["Column", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]
    d["Count"] = d["Count"].astype(int)
    return rounded(d, 2)


def zone_summary(df: pd.DataFrame) -> pd.DataFrame:
    z = (df.groupby("Zone")["Egg_Price"]
           .agg(Mean="mean", Std="std", Min="min", Median="median", Max="max")
           .sort_values("Mean", ascending=False).reset_index())
    z["CV_%"] = 100 * z["Std"] / z["Mean"]
    return rounded(z, 2)


def figures(df: pd.DataFrame, namakkal: pd.DataFrame) -> list:
    set_plot_style()
    figs: list = []
    order = df.groupby("Zone")["Egg_Price"].mean().sort_values(ascending=False).index.tolist()
    palette = [ZONE_COLORS[z] for z in order]

    # Fig 1 ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.histplot(df["Egg_Price"], bins=45, kde=True, color=ACCENT, alpha=0.5, ax=ax)
    ax.set(title="Distribution of Egg Price (All Zones)", xlabel=PRICE_LABEL, ylabel="Count")
    _save(fig, "fig01_price_distribution.png",
          "Distribution of Egg Price (all zones, all dates).", figs)

    # Fig 2 ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=df, x="Zone", y="Egg_Price", order=order, hue="Zone",
                palette=dict(zip(order, palette)), legend=False, ax=ax, linewidth=0.9)
    ax.set(title="Egg Price Distribution by Zone", ylabel=PRICE_LABEL)
    _save(fig, "fig02_price_by_zone_boxplot.png",
          "Egg price spread by zone (box plot); zones ordered by mean price.", figs)

    # Fig 3 ---------------------------------------------------------------
    means = df.groupby("Zone")["Egg_Price"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(means.index, means.values, color=palette)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(title="Average Egg Price by Zone", xlabel="Zone",
           ylabel="Mean Egg Price (INR / 100 eggs)", ylim=(0, means.max() * 1.1))
    _save(fig, "fig03_avg_price_by_zone.png", "Average egg price by zone.", figs)

    # Fig 4 ---------------------------------------------------------------
    mon = df.groupby(df["Date"].dt.month)["Egg_Price"].mean()
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([labels[m - 1] for m in mon.index], mon.values, color="#52866A")
    ax.set(title="Average Egg Price by Month (Seasonality)",
           ylabel="Mean Egg Price (INR / 100 eggs)")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, "fig04_avg_price_by_month.png",
          "Average egg price by calendar month (raw, not trend-adjusted).", figs)

    # Fig 5 ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sample = df.sample(frac=0.35, random_state=7)
    sns.scatterplot(data=sample, x="Maize_Price", y="Egg_Price", hue="Zone",
                    palette=ZONE_COLORS, s=16, alpha=0.75, edgecolor="none", ax=ax)
    ax.set(title="Maize (Feed) Price vs Egg Price", xlabel="Maize_Price (INR / quintal)",
           ylabel="Egg_Price")
    ax.legend(title="Zone", fontsize=8, title_fontsize=9, loc="upper left")
    _save(fig, "fig05_maize_vs_egg_scatter.png",
          "Maize (feed) price vs egg price, coloured by zone (35% sample for legibility).", figs)

    # Fig 6 ---------------------------------------------------------------
    corr = df[NUMERIC].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn", vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Heatmap")
    _save(fig, "fig06_correlation_heatmap.png",
          "Correlation heatmap across price, cost, weather and outbreak variables.", figs)

    # Fig 7 ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for z in ["Namakkal", "Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Delhi"]:
        s = df[df["Zone"] == z]
        ax.plot(s["Date"], s["Egg_Price"], lw=0.9, color=ZONE_COLORS[z], label=z)
    ax.set(title=f"Zone-wise Egg Price Trend ({df['Date'].min():%b %Y} - {df['Date'].max():%b %Y})",
           xlabel="Date", ylabel=PRICE_LABEL)
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    _save(fig, "fig07_zone_price_trend.png",
          f"Zone-wise egg price trend, {df['Date'].min():%b %Y} - {df['Date'].max():%b %Y}.", figs)

    # Fig 8 ---------------------------------------------------------------
    nk = namakkal.set_index("Date")["Egg_Price"].asfreq("D")
    vol = nk.rolling(30).std()
    events = load_events(RAW_BIRD_FLU)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for ev in events[events["Zone"] == "Namakkal"].itertuples():
        ax.axvspan(ev.Start_Date, ev.End_Date, color=ACCENT_2, alpha=0.12, lw=0)
    ax.plot(vol.index, vol.values, color=ACCENT_2, lw=1.3)
    ax.set(title="30-Day Rolling Volatility - Namakkal Zone", ylabel="Rolling Std Dev (INR)")
    _save(fig, "fig08_namakkal_rolling_volatility.png",
          "30-day rolling volatility (std. dev.), Namakkal - shaded bands are outbreak windows.",
          figs)

    # Fig 9 ---------------------------------------------------------------
    dec = seasonal_decompose(nk, model="additive", period=365, extrapolate_trend=365)
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for ax, (series, name) in zip(axes, [(dec.observed, "Egg_Price"), (dec.trend, "Trend"),
                                         (dec.seasonal, "Seasonal"), (dec.resid, "Resid")]):
        if name == "Resid":
            ax.scatter(series.index, series.values, s=8, color=ACCENT)
            ax.axhline(0, color="#999999", lw=0.8)
        else:
            ax.plot(series.index, series.values, color=ACCENT, lw=0.9)
        ax.set_ylabel(name)
    axes[0].set_title("Additive Seasonal Decomposition - Namakkal")
    fig.tight_layout()
    _save(fig, "fig09_namakkal_seasonal_decomposition.png",
          "Additive seasonal decomposition (Namakkal): trend, seasonal and residual components.",
          figs)

    # Fig 10 --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(nk, lags=40, ax=axes[0], color=ACCENT, vlines_kwargs={"colors": ACCENT})
    plot_pacf(nk, lags=40, ax=axes[1], method="ywm", color=ACCENT_2,
              vlines_kwargs={"colors": ACCENT_2})
    axes[0].set_title("Autocorrelation (ACF) - Namakkal")
    axes[1].set_title("Partial Autocorrelation (PACF) - Namakkal")
    _save(fig, "fig10_namakkal_acf_pacf.png",
          "Autocorrelation (ACF) and partial autocorrelation (PACF), Namakkal zone.", figs)

    return figs, corr, dec


def main():
    banner("SECTION 5 - EXPLORATORY DATA ANALYSIS")
    df = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    namakkal = pd.read_csv(SUBSET_NAMAKKAL, parse_dates=["Date"])

    desc = descriptive(df)
    zones = zone_summary(df)
    print(desc.to_string(index=False))
    print()
    print(zones.to_string(index=False))

    figs, corr, _ = figures(df, namakkal)
    corr_t = rounded(corr.reset_index().rename(columns={"index": "Variable"}), 3)
    print()
    print(corr_t.to_string(index=False))

    save_table(desc, "s5_descriptive_statistics")
    save_table(zones, "s5_zone_summary")
    save_table(corr_t, "s5_correlation_matrix")

    lines = ["# Section 5 - Exploratory Data Analysis\n",
             "## Descriptive statistics (integrated dataset)\n", desc.to_markdown(index=False), "\n",
             "## Zone summary\n", zones.to_markdown(index=False), "\n",
             "## Correlation matrix\n", corr_t.to_markdown(index=False), "\n",
             "## Figures\n"]
    for i, (name, cap) in enumerate(figs, 1):
        lines.append(f"**Fig. {i}** - {cap}\n\n![Fig {i}](../figures/{name})\n")
    (REPORT_DIR / "s5_eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    step("report saved: outputs/reports/s5_eda_report.md")
    return desc, zones, corr


if __name__ == "__main__":
    main()
