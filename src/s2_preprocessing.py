"""
s2_preprocessing.py
-------------------
Section 2 - Data Preprocessing and Cleansing.

Applies the seven cleansing steps from the report, in order, logging the
row count after each one:

 1. remove exact duplicate rows
 2. standardise Zone text (trim, collapse spaces, title-case)
 3. parse Date through a multi-format parser
 4. convert invalid (<= 0) prices to missing
 5. time-based linear interpolation within each zone (edges: nearest value)
 6. collapse residual same Zone+Date rows by averaging
 7. shock-aware outlier treatment: IQR per zone on the deviation from the
    15-day rolling median (detrended), cross-checked against the outbreak
    windows -> winsorise errors, keep genuine market shocks

Output: data/processed/cleaned_egg_price.csv (Date, Zone, Egg_Price)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import CLEANED_EGG, RAW_BIRD_FLU, RAW_EGG, REPORT_DIR, ZONES
from utils import (
    banner,
    in_outbreak_window,
    iqr_bounds,
    load_events,
    local_level,
    normalise_zone,
    parse_multi_format_date,
    save_table,
    step,
)


def clean(raw: pd.DataFrame, events: pd.DataFrame):
    log = [("Raw rows collected", len(raw), "")]
    df = raw.copy()

    # 1. exact duplicates -------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(("1. Removed exact duplicate rows", len(df), f"-{before - len(df)} rows"))

    # 2. zone standardisation --------------------------------------------------
    n_before = df["Zone"].nunique()
    df["Zone"] = df["Zone"].map(normalise_zone)
    unknown = sorted(set(df["Zone"]) - set(ZONES))
    assert not unknown, f"Unmapped zone names: {unknown}"
    log.append(("2. Standardised Zone text", len(df),
                f"{n_before} spellings -> {df['Zone'].nunique()} zones"))

    # 3. multi-format date parsing ---------------------------------------------
    df["Date"] = df["Date"].map(parse_multi_format_date)
    failed = int(df["Date"].isna().sum())
    log.append(("3. Parsed Date (ISO, DD-MM-YYYY, DD/MM/YYYY, YYYY.MM.DD)", len(df),
                f"{failed} rows failed to parse"))
    df = df.dropna(subset=["Date"])

    # 4. invalid prices -> missing ---------------------------------------------
    df["Egg_Price"] = pd.to_numeric(df["Egg_Price"], errors="coerce")
    invalid = int((df["Egg_Price"] <= 0).sum())
    df.loc[df["Egg_Price"] <= 0, "Egg_Price"] = np.nan
    missing_before = int(df["Egg_Price"].isna().sum())
    log.append(("4. Converted invalid (<= 0) prices to missing", len(df),
                f"{invalid} invalid -> NaN ({missing_before} missing in total)"))

    # 5. per-zone time interpolation -------------------------------------------
    df = df.sort_values(["Zone", "Date"], kind="stable").reset_index(drop=True)
    parts = []
    for zone, g in df.groupby("Zone", sort=False):
        s = g.set_index("Date")["Egg_Price"]
        s = s.interpolate(method="time").ffill().bfill()
        parts.append(g.assign(Egg_Price=s.values))
    df = pd.concat(parts, ignore_index=True)
    log.append(("5. Time-based interpolation within each zone", len(df),
                f"missing after imputation: {int(df['Egg_Price'].isna().sum())}"))

    # 6. collapse residual same Zone+Date keys ---------------------------------
    before = len(df)
    df = df.groupby(["Zone", "Date"], as_index=False, sort=False)["Egg_Price"].mean()
    log.append(("6. Collapsed same Zone+Date rows by averaging", len(df),
                f"-{before - len(df)} rows"))

    # 7. shock-aware outlier treatment -----------------------------------------
    #    IQR bounds per zone on the deviation from the local level (15-day
    #    centred rolling median), so the multi-year trend is not read as outliers.
    df["In_Outbreak_Window"] = in_outbreak_window(df["Date"], df["Zone"], events)
    decisions = []
    for zone in ZONES:
        m = df["Zone"] == zone
        idx = df.index[m]
        level = local_level(df.loc[m, "Egg_Price"].reset_index(drop=True))
        level.index = idx
        resid = df.loc[m, "Egg_Price"] - level
        lo, hi = iqr_bounds(resid)
        flagged = idx[((resid < lo) | (resid > hi)).values]
        for i in flagged:
            genuine = bool(df.at[i, "In_Outbreak_Window"])
            original = df.at[i, "Egg_Price"]
            capped = level[i] + float(np.clip(resid[i], lo, hi))
            new = original if genuine else capped
            decisions.append({
                "Zone": zone, "Date": df.at[i, "Date"].date(),
                "Original_Price": round(original, 2), "Local_Level": round(level[i], 2),
                "Deviation": round(resid[i], 2), "Lower_Bound_Dev": round(lo, 2),
                "Upper_Bound_Dev": round(hi, 2),
                "Decision": "Kept (outbreak window - genuine shock)" if genuine
                            else "Winsorised (data-entry error)",
                "Treated_Price": round(new, 2),
            })
            df.at[i, "Egg_Price"] = new
    dec = pd.DataFrame(decisions)
    n_wins = int(dec["Decision"].str.startswith("Winsorised").sum()) if len(dec) else 0
    n_kept = len(dec) - n_wins
    log.append(("7. Outlier treatment (IQR per zone x outbreak cross-check)", len(df),
                f"{len(dec)} flagged: {n_wins} winsorised, {n_kept} kept as genuine shocks"))

    df["Egg_Price"] = df["Egg_Price"].round(2)
    df = df.sort_values(["Zone", "Date"]).reset_index(drop=True)[["Date", "Zone", "Egg_Price"]]

    log_df = pd.DataFrame(log, columns=["Step", "Rows_After_Step", "Detail"])
    return df, log_df, dec, dict(invalid=invalid, missing_before=missing_before,
                                 winsorised=n_wins, kept=n_kept)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    checks = [
        ("Rows x columns", f"{df.shape[0]:,} x {df.shape[1]}"),
        ("Missing values", int(df.isna().sum().sum())),
        ("Duplicate Zone+Date keys", int(df.duplicated(["Zone", "Date"]).sum())),
        ("Non-numeric or non-positive prices", int((~(df["Egg_Price"] > 0)).sum())),
        ("Zones", ", ".join(sorted(df["Zone"].unique()))),
        ("Date range", f"{df['Date'].min().date()} -> {df['Date'].max().date()}"),
        ("Rows per zone", ", ".join(f"{z}={n}" for z, n in df["Zone"].value_counts().sort_index().items())),
    ]
    out = pd.DataFrame(checks, columns=["Validation_Check", "Result"])
    assert df.isna().sum().sum() == 0
    assert not df.duplicated(["Zone", "Date"]).any()
    assert (df["Egg_Price"] > 0).all()
    return out


def main():
    banner("SECTION 2 - DATA PREPROCESSING AND CLEANSING")
    raw = pd.read_csv(RAW_EGG, dtype={"Date": str, "Zone": str})
    events = load_events(RAW_BIRD_FLU)
    cleaned, log_df, decisions, stats = clean(raw, events)
    checks = validate(cleaned)

    print(log_df.to_string(index=False))
    print()
    print(checks.to_string(index=False))

    out = cleaned.copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(CLEANED_EGG, index=False)
    step(f"saved: data/processed/{CLEANED_EGG.name} ({len(out):,} rows)")

    save_table(log_df, "s2_cleaning_log")
    save_table(decisions, "s2_outlier_decisions")
    save_table(checks, "s2_validation_checks")

    lines = ["# Section 2 - Data Preprocessing and Cleansing\n",
             "## Cleansing steps applied\n", log_df.to_markdown(index=False), "\n",
             "## Final validation\n", checks.to_markdown(index=False), "\n",
             "## Outliers kept as genuine market shocks\n",
             decisions[decisions["Decision"].str.startswith("Kept")].to_markdown(index=False)
             if len(decisions) else "_none_", "\n",
             "## Justification of methods\n",
             "- **Time-based interpolation** instead of a mean/median fill: prices within a zone "
             "are a smooth, autocorrelated series, so interpolation preserves the local trend.\n",
             "- **Invalid prices become missing** so they are repaired by the same logic as real "
             "gaps instead of being kept as zeros.\n",
             "- **Outliers are not blindly deleted**: IQR bounds are taken on each price's deviation "
             "from its 15-day rolling median, so the multi-year trend is not mistaken for outliers. "
             "Every flag is checked against that zone's outbreak windows; only flags outside a "
             "window are treated as entry errors and capped (winsorised) at the IQR bound.\n",
             "- **Key-based duplicates are averaged** rather than keeping the first copy, so no "
             "information from either copy is discarded.\n"]
    (REPORT_DIR / "s2_preprocessing_report.md").write_text("\n".join(lines), encoding="utf-8")
    step("report saved: outputs/reports/s2_preprocessing_report.md")
    return cleaned, log_df, decisions, stats


if __name__ == "__main__":
    main()
