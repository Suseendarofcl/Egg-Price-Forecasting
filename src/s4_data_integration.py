"""
s4_data_integration.py
----------------------
Section 4 - Data Integration.

Merges the cleaned primary egg-price series with the four supporting
sources using left joins from the primary series (no price row is lost):

  maize / feed price ..... national daily  -> joined on Date
  diesel / fuel price .... national daily  -> joined on Date
  weather ................ zone + daily    -> joined on Date + Zone
  bird-flu outbreaks ..... zone windows    -> converted to a binary Bird_Flu flag

Also builds the two analysis subsets used later:
  - Namakkal-only view (volatility, decomposition, ACF/PACF)
  - Festival-season view (Oct-Dec, all zones)

NOTE: execution order is 1 -> 2 -> 4 -> 3 -> 5 -> 6 because feature
engineering (Section 3) is built on top of this integrated dataset.
"""

from __future__ import annotations

import pandas as pd

from config import (
    CLEANED_EGG,
    FESTIVAL_MONTHS,
    INTEGRATED,
    RAW_BIRD_FLU,
    RAW_DIESEL,
    RAW_MAIZE,
    RAW_WEATHER,
    REPORT_DIR,
    SUBSET_FESTIVAL,
    SUBSET_NAMAKKAL,
)
from utils import banner, in_outbreak_window, load_events, save_table, step


def _interp_daily(df: pd.DataFrame, col: str) -> pd.DataFrame:
    s = df.set_index("Date")[col].interpolate(method="time").ffill().bfill()
    return df.assign(**{col: s.values})


def load_sources():
    egg = pd.read_csv(CLEANED_EGG, parse_dates=["Date"])
    maize = pd.read_csv(RAW_MAIZE, parse_dates=["Date"]).sort_values("Date")
    diesel = pd.read_csv(RAW_DIESEL, parse_dates=["Date"]).sort_values("Date")
    weather = pd.read_csv(RAW_WEATHER, parse_dates=["Date"]).sort_values(["Zone", "Date"])
    events = load_events(RAW_BIRD_FLU)
    return egg, maize, diesel, weather, events


def integrate(egg, maize, diesel, weather, events):
    audit = []

    m_before = int(maize["Maize_Price"].isna().sum())
    maize = _interp_daily(maize, "Maize_Price")
    audit.append(("Maize / feed price (Agmarknet-style)", "Date", len(maize), m_before, 0))

    d_before = int(diesel["Diesel_Price"].isna().sum())
    diesel = _interp_daily(diesel, "Diesel_Price")
    audit.append(("Diesel / fuel price (PPAC-style)", "Date", len(diesel), d_before, 0))

    w_before = int(weather[["Temperature", "Humidity"]].isna().sum().sum())
    parts = []
    for _, g in weather.groupby("Zone", sort=False):
        g = _interp_daily(g, "Temperature")
        g = _interp_daily(g, "Humidity")
        parts.append(g)
    weather = pd.concat(parts, ignore_index=True)
    audit.append(("Weather - Temperature, Humidity (IMD-style)", "Date + Zone",
                  len(weather), w_before, 0))

    df = (egg.merge(maize, on="Date", how="left")
             .merge(diesel, on="Date", how="left")
             .merge(weather, on=["Date", "Zone"], how="left"))
    df["Bird_Flu"] = in_outbreak_window(df["Date"], df["Zone"], events).astype(int)
    audit.append(("Bird-flu outbreak windows (DAHD-style)", "Date in window, per Zone",
                  len(events), 0, 0))

    df = df[["Zone", "Date", "Egg_Price", "Maize_Price", "Diesel_Price",
             "Temperature", "Humidity", "Bird_Flu"]]
    df = df.sort_values(["Zone", "Date"]).reset_index(drop=True)
    df = df.round({"Egg_Price": 2, "Maize_Price": 1, "Diesel_Price": 2,
                   "Temperature": 1, "Humidity": 1})

    assert len(df) == len(egg), "left join must not add or drop primary rows"
    assert df.isna().sum().sum() == 0, "integrated dataset has gaps"

    audit_df = pd.DataFrame(audit, columns=["Source", "Join_Key", "Source_Rows",
                                            "Missing_Before", "Missing_After"])
    return df, audit_df


def main():
    banner("SECTION 4 - DATA INTEGRATION")
    df, audit = integrate(*load_sources())
    print(audit.to_string(index=False))
    step(f"integrated dataset: {df.shape[0]:,} rows x {df.shape[1]} columns "
         f"({', '.join(df.columns)})")
    step(f"rows inside an outbreak window (Bird_Flu = 1): {int(df['Bird_Flu'].sum())}")

    out = df.assign(Date=df["Date"].dt.strftime("%Y-%m-%d"))
    out.to_csv(INTEGRATED, index=False)
    step(f"saved: data/processed/{INTEGRATED.name}")

    namakkal = out[out["Zone"] == "Namakkal"]
    festival = out[df["Date"].dt.month.isin(FESTIVAL_MONTHS)]
    namakkal.to_csv(SUBSET_NAMAKKAL, index=False)
    festival.to_csv(SUBSET_FESTIVAL, index=False)
    step(f"subset: Namakkal only ............ {len(namakkal):,} rows -> data/subsets/{SUBSET_NAMAKKAL.name}")
    step(f"subset: festival season (Oct-Dec)  {len(festival):,} rows -> data/subsets/{SUBSET_FESTIVAL.name}")

    subsets = pd.DataFrame([
        ("Zone-specific subset - Namakkal only", len(namakkal),
         "single-zone volatility, decomposition, ACF/PACF (Section 5)"),
        ("Festival-season subset - Oct-Dec, all zones", len(festival),
         "seasonal demand behaviour vs rest of year"),
    ], columns=["Subset", "Rows", "Used_For"])
    save_table(audit, "s4_integration_sources")
    save_table(subsets, "s4_subsets")

    lines = ["# Section 4 - Data Integration\n",
             "## Sources merged\n", audit.to_markdown(index=False), "\n",
             f"**Integrated dataset:** {df.shape[0]:,} rows x {df.shape[1]} columns "
             f"({', '.join(df.columns)}).\n",
             "## Subsets / views created\n", subsets.to_markdown(index=False), "\n",
             "## Integration strategy\n",
             "- National sources (feed, diesel) merge on Date only - they are not zone-specific, "
             "so no row duplication is introduced.\n",
             "- Zone-specific sources (weather, outbreaks) merge on the Date + Zone key so each "
             "zone keeps its own local conditions.\n",
             "- Every join is a left join from the primary price series, so no price observation "
             "is lost even if a supporting source has a gap on that date (gaps are interpolated "
             "within each source first).\n"]
    (REPORT_DIR / "s4_integration_report.md").write_text("\n".join(lines), encoding="utf-8")
    step("report saved: outputs/reports/s4_integration_report.md")
    return df


if __name__ == "__main__":
    main()
