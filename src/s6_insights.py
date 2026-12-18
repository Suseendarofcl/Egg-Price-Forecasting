"""
s6_insights.py
--------------
Section 6 - Key Insights and Interpretation.

Every number quoted in the insights is computed here from the pipeline
outputs (nothing is typed in by hand), so the write-up always matches the
data it was run on. Also writes a side-by-side check of the headline
figures printed in the Review-2 PDF against this run.

Outputs:
  outputs/reports/s6_key_insights.md
  outputs/reports/insights_summary.json
  outputs/tables/s6_report_vs_pipeline.csv
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

from config import (
    FESTIVAL_MONTHS,
    INTEGRATED,
    RAW_BIRD_FLU,
    REPORT_DIR,
    SUBSET_NAMAKKAL,
    TABLE_DIR,
)
from utils import banner, load_events, save_table, step

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Headline figures as printed in the Review-2 PDF (for the reconciliation table)
REPORT_VALUES = {
    "Total raw rows": 4621,
    "Missing Egg_Price values": 159,
    "Exact duplicate rows": 51,
    "Invalid entries (price <= 0)": 13,
    "Distinct zone spellings": 24,
    "Non-standard date formats": 45,
    "IQR outliers flagged (raw)": 161,
    "Rows after exact dedup": 4570,
    "Residual Zone+Date rows collapsed": 4,
    "Outliers winsorised": 162,
    "Outliers kept (outbreak windows)": 8,
    "Cleaned / integrated rows": 4566,
    "Model-ready rows after feature engineering": 4386,
    "Namakkal subset rows": 761,
    "Festival-season subset rows": 1104,
    "Egg_Price mean": 535.35,
    "Egg_Price std": 33.24,
    "Mumbai mean": 577.36,
    "Namakkal mean": 495.44,
    "Mumbai-Namakkal gap": 81.92,
    "Mumbai std": 22.62,
    "Bengaluru std": 14.70,
    "corr(Egg, Maize)": 0.380,
    "corr(Egg, Diesel)": 0.341,
    "corr(Maize, Diesel)": 0.759,
    "corr(Egg, Temperature)": -0.139,
    "corr(Egg, Humidity)": -0.076,
    "corr(Egg, Bird_Flu)": 0.008,
    "Multi-year trend (%)": 9.53,
}


def compute(df: pd.DataFrame, nk: pd.DataFrame, events: pd.DataFrame) -> dict:
    zone = df.groupby("Zone")["Egg_Price"].agg(["mean", "std"])
    hi_z, lo_z = zone["mean"].idxmax(), zone["mean"].idxmin()
    vol_hi, vol_lo = zone["std"].idxmax(), zone["std"].idxmin()
    corr = df[["Egg_Price", "Maize_Price", "Diesel_Price", "Temperature",
               "Humidity", "Bird_Flu"]].corr()

    # multi-year trend: linear fit on the all-zone daily mean price
    daily = df.groupby("Date")["Egg_Price"].mean()
    x = np.arange(len(daily))
    slope, intercept = np.polyfit(x, daily.values, 1)
    start, end = intercept, intercept + slope * x[-1]
    trend_pct = 100 * (end - start) / start

    # raw month means (confounded by trend)
    raw_month = df.groupby(df["Date"].dt.month)["Egg_Price"].mean()

    # trend-adjusted seasonality from the Namakkal decomposition
    s = nk.set_index("Date")["Egg_Price"].asfreq("D")
    dec = seasonal_decompose(s, model="additive", period=365, extrapolate_trend=365)
    seas_month = dec.seasonal.groupby(dec.seasonal.index.month).mean()
    festival_uplift = seas_month.loc[FESTIVAL_MONTHS].mean()
    aug_sep_dip = seas_month.loc[[8, 9]].mean()

    # festival subset vs rest of year, detrended per zone
    d = df.copy()
    d["detrended"] = d["Egg_Price"] - d.groupby("Zone")["Egg_Price"].transform(
        lambda v: v.rolling(365, center=True, min_periods=60).mean())
    fest = d["Date"].dt.month.isin(FESTIVAL_MONTHS)
    fest_gap = d.loc[fest, "detrended"].mean() - d.loc[~fest, "detrended"].mean()

    # ACF / PACF
    a = acf(s, nlags=40, fft=True)
    p = pacf(s, nlags=40, method="ywm")
    ci = 1.96 / np.sqrt(len(s))
    pacf_sig = [k for k in range(1, 41) if abs(p[k]) > ci]

    # volatility inside vs outside Namakkal outbreak windows
    vol = s.rolling(30).std()
    in_win = pd.Series(False, index=vol.index)
    for ev in events[events["Zone"] == "Namakkal"].itertuples():
        # a 30-day window "feels" an outbreak for 30 days after it starts
        in_win |= (vol.index >= ev.Start_Date) & (vol.index <= ev.End_Date + pd.Timedelta(days=29))
    vol_peak = vol[in_win].max()
    vol_base = vol[~in_win].median()

    return {
        "zone_high": hi_z, "zone_high_mean": zone.loc[hi_z, "mean"],
        "zone_low": lo_z, "zone_low_mean": zone.loc[lo_z, "mean"],
        "zone_gap": zone.loc[hi_z, "mean"] - zone.loc[lo_z, "mean"],
        "vol_high": vol_hi, "vol_high_std": zone.loc[vol_hi, "std"],
        "vol_low": vol_lo, "vol_low_std": zone.loc[vol_lo, "std"],
        "corr_maize": corr.loc["Egg_Price", "Maize_Price"],
        "corr_diesel": corr.loc["Egg_Price", "Diesel_Price"],
        "corr_maize_diesel": corr.loc["Maize_Price", "Diesel_Price"],
        "corr_temp": corr.loc["Egg_Price", "Temperature"],
        "corr_hum": corr.loc["Egg_Price", "Humidity"],
        "corr_flu": corr.loc["Egg_Price", "Bird_Flu"],
        "trend_pct": trend_pct,
        "raw_month_peak": MONTHS[int(raw_month.idxmax()) - 1],
        "raw_month_range": raw_month.max() - raw_month.min(),
        "seasonal_festival_uplift": festival_uplift,
        "seasonal_aug_sep_dip": aug_sep_dip,
        "seasonal_peak_month": MONTHS[int(seas_month.idxmax()) - 1],
        "festival_detrended_gap": fest_gap,
        "acf_lag1": a[1], "acf_lag40": a[40],
        "pacf_lag1": p[1], "pacf_lag2": p[2], "pacf_significant_lags": pacf_sig[:8],
        "vol_peak_outbreak": vol_peak, "vol_baseline_median": vol_base,
        "egg_mean": df["Egg_Price"].mean(), "egg_std": df["Egg_Price"].std(),
        "mumbai_mean": zone.loc["Mumbai", "mean"], "namakkal_mean": zone.loc["Namakkal", "mean"],
        "mumbai_std": zone.loc["Mumbai", "std"], "bengaluru_std": zone.loc["Bengaluru", "std"],
    }


def lasso_summary() -> tuple[list, list]:
    path = TABLE_DIR / "s3_lasso_coefficients.csv"
    if not path.exists():
        return [], []
    c = pd.read_csv(path)
    kept = c[c["Selected"] == "Retained"]["Feature"].tolist()
    dropped = c[c["Selected"] == "Dropped"]["Feature"].tolist()
    return kept, dropped


def reconciliation(r: dict) -> pd.DataFrame:
    def t(name):
        f = TABLE_DIR / name
        return pd.read_csv(f) if f.exists() else None

    s1 = t("s1_data_quality_summary.csv")
    log = t("s2_cleaning_log.csv")
    dec = t("s2_outlier_decisions.csv")
    sub = t("s4_subsets.csv")
    fe = pd.read_csv(TABLE_DIR.parent.parent / "data" / "processed" / "feature_engineered_unscaled.csv",
                     usecols=["Date"])

    def s1v(label):
        row = s1[s1["Issue"].str.startswith(label)]["Count"].iloc[0]
        return int(str(row).split()[0])

    pipeline = {
        "Total raw rows": s1v("Total raw rows"),
        "Missing Egg_Price values": s1v("Missing"),
        "Exact duplicate rows": s1v("Exact duplicate"),
        "Invalid entries (price <= 0)": s1v("Invalid"),
        "Distinct zone spellings": s1v("Inconsistent Zone"),
        "Non-standard date formats": s1v("Non-standard"),
        "IQR outliers flagged (raw)": s1v("Statistical outliers"),
        "Rows after exact dedup": int(log.iloc[1]["Rows_After_Step"]),
        "Residual Zone+Date rows collapsed": int(log.iloc[5]["Rows_After_Step"] - log.iloc[6]["Rows_After_Step"]),
        "Outliers winsorised": int(dec["Decision"].str.startswith("Winsorised").sum()),
        "Outliers kept (outbreak windows)": int(dec["Decision"].str.startswith("Kept").sum()),
        "Cleaned / integrated rows": int(log.iloc[-1]["Rows_After_Step"]),
        "Model-ready rows after feature engineering": len(fe),
        "Namakkal subset rows": int(sub.iloc[0]["Rows"]),
        "Festival-season subset rows": int(sub.iloc[1]["Rows"]),
        "Egg_Price mean": r["egg_mean"], "Egg_Price std": r["egg_std"],
        "Mumbai mean": r["mumbai_mean"], "Namakkal mean": r["namakkal_mean"],
        "Mumbai-Namakkal gap": r["mumbai_mean"] - r["namakkal_mean"],
        "Mumbai std": r["mumbai_std"], "Bengaluru std": r["bengaluru_std"],
        "corr(Egg, Maize)": r["corr_maize"], "corr(Egg, Diesel)": r["corr_diesel"],
        "corr(Maize, Diesel)": r["corr_maize_diesel"], "corr(Egg, Temperature)": r["corr_temp"],
        "corr(Egg, Humidity)": r["corr_hum"], "corr(Egg, Bird_Flu)": r["corr_flu"],
        "Multi-year trend (%)": r["trend_pct"],
    }
    rows = []
    for k, rep in REPORT_VALUES.items():
        pv = pipeline[k]
        if isinstance(rep, int):
            this = int(pv)
            note = "exact match" if this == rep else "update value in report"
        else:
            this = round(float(pv), 3)
            diff = this - rep
            note = "match (rounding)" if abs(diff) < 0.01 else f"update value in report (diff {diff:+.3f})"
        rows.append({"Metric": k, "Review2_PDF": rep, "This_Pipeline": this, "Status": note})
    return pd.DataFrame(rows)


def write(r: dict, kept: list, dropped: list) -> str:
    f = lambda v, n=2: f"{v:,.{n}f}"  # noqa: E731
    pos_lags = ", ".join(str(k) for k in r["pacf_significant_lags"][:4])
    top = ", ".join(kept[:4]) if kept else "short-lag / rolling features"
    md = f"""# Section 6 - Key Insights and Interpretation

_All figures below are computed by `src/s6_insights.py` from the integrated dataset._

## Major findings from EDA

1. **Strong zone-wise price gap.** {r['zone_high']} is the most expensive zone
   (mean INR {f(r['zone_high_mean'])} / 100 eggs) and {r['zone_low']} the cheapest
   (mean INR {f(r['zone_low_mean'])}) - a gap of **INR {f(r['zone_gap'])}**. A single
   national average would hide these regional differences, supporting the zone-wise
   approach proposed in Review 1.

2. **Expensive zones also swing more.** {r['vol_high']} is the most volatile zone
   (std ~ INR {f(r['vol_high_std'])}) while {r['vol_low']} is the most stable
   (std ~ INR {f(r['vol_low_std'])}). This matters for interval / uncertainty estimates
   in later modelling.

3. **Feed and fuel are genuine but partial drivers.** Egg price correlates moderately
   with Maize_Price (r = {f(r['corr_maize'], 3)}) and Diesel_Price
   (r = {f(r['corr_diesel'], 3)}). Maize and Diesel are strongly correlated with each other
   (r = {f(r['corr_maize_diesel'], 3)}), so giving both full weight in one model is
   largely redundant.

4. **Raw weather is a weak predictor.** Temperature r = {f(r['corr_temp'], 3)},
   Humidity r = {f(r['corr_hum'], 3)}. Weather matters more through the encoded seasonal
   signals (Month_sin/cos, Is_Festival_Season) than as raw readings.

5. **Trend must be removed before judging seasonality.** The raw month-wise average
   (Fig. 4) looks almost flat (max-min spread only INR {f(r['raw_month_range'])}, peaking in
   {r['raw_month_peak']}) because it is confounded by the **~{f(r['trend_pct'])}%**
   multi-year upward trend. The Namakkal decomposition (Fig. 9) removes the trend and shows
   a festival-season uplift of **+INR {f(r['seasonal_festival_uplift'])}** on average in
   Oct-Dec (peak month {r['seasonal_peak_month']}) and a dip of
   **INR {f(r['seasonal_aug_sep_dip'])}** in Aug-Sep. Across all zones, detrended Oct-Dec
   prices sit INR {f(r['festival_detrended_gap'])} above the rest of the year.

6. **Strong persistence.** ACF (Fig. 10) is {f(r['acf_lag1'], 3)} at lag 1 and still
   {f(r['acf_lag40'], 3)} at lag 40 - a very slow decay - while PACF is
   {f(r['pacf_lag1'], 3)} at lag 1 and {f(r['pacf_lag2'], 3)} at lag 2 before dropping
   towards the confidence band (first significant lags: {pos_lags}). This is the signature
   of a trending, persistent series and supports lag/rolling features and models with
   explicit temporal dependence (SARIMAX, LSTM/GRU).

7. **Outbreak shocks carry information that correlation hides.** Namakkal's 30-day
   rolling volatility (Fig. 8) peaks at INR {f(r['vol_peak_outbreak'])} after outbreak
   windows versus a baseline median of INR {f(r['vol_baseline_median'])}, yet the linear
   correlation of Bird_Flu with price is only r = {f(r['corr_flu'], 3)} because shocks are
   short, large and roughly balanced in direction.

## Implications for model selection (next stage)

- The LASSO pass (Section 3) ranks **{top}** highest, and the ACF decays slowly, so
  models should use recent history explicitly: **SARIMAX** as the statistical baseline and
  **Random Forest / LightGBM** on the engineered lag + rolling feature set.
- The trend-adjusted seasonal component justifies keeping Month_sin / Month_cos and
  Is_Festival_Season in every model, and supports trying **LSTM / GRU**, which can learn
  trend and seasonality jointly.
- Zone-level differences in both mean and volatility support **zone-wise (or
  zone-as-feature) modelling** over a single pooled national model through Review 3.
- Features LASSO shrank to zero: {', '.join(dropped) if dropped else 'none'}.
"""
    return md


def main():
    banner("SECTION 6 - KEY INSIGHTS AND INTERPRETATION")
    df = pd.read_csv(INTEGRATED, parse_dates=["Date"])
    nk = pd.read_csv(SUBSET_NAMAKKAL, parse_dates=["Date"])
    events = load_events(RAW_BIRD_FLU)

    r = compute(df, nk, events)
    kept, dropped = lasso_summary()
    md = write(r, kept, dropped)
    (REPORT_DIR / "s6_key_insights.md").write_text(md, encoding="utf-8")
    print(md)
    step("report saved: outputs/reports/s6_key_insights.md")

    clean = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                 [int(i) for i in v] if isinstance(v, list) else v) for k, v in r.items()}
    (REPORT_DIR / "insights_summary.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    step("saved: outputs/reports/insights_summary.json")

    rec = reconciliation(r)
    save_table(rec, "s6_report_vs_pipeline")
    print(rec.to_string(index=False))
    return r


if __name__ == "__main__":
    main()
