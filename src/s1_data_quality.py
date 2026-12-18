"""
s1_data_quality.py
------------------
Section 1 - Data Quality Assessment.

Audits the raw collected egg-price file BEFORE any cleaning: missing values,
exact duplicates, near-duplicate keys, invalid entries, zone-name
inconsistencies, non-standard date formats and IQR outliers (per zone).
Nothing is modified here - this script only measures and documents.
"""

from __future__ import annotations

import pandas as pd

from config import RAW_EGG, REPORT_DIR, ZONES
from utils import (banner, iqr_bounds, is_iso_date, local_level, normalise_zone,
                   parse_multi_format_date, save_table, step)


def detect_date_format(value: str) -> str:
    text = str(value).strip()
    if is_iso_date(text):
        return "YYYY-MM-DD (ISO)"
    if len(text) == 10 and text[2] == "-" and text[5] == "-":
        return "DD-MM-YYYY"
    if len(text) == 10 and text[2] == "/" and text[5] == "/":
        return "DD/MM/YYYY"
    if len(text) == 10 and text[4] == "." and text[7] == ".":
        return "YYYY.MM.DD"
    return "Unrecognised"


def assess(raw: pd.DataFrame) -> dict:
    n = len(raw)
    price = pd.to_numeric(raw["Egg_Price"], errors="coerce")

    missing = int(price.isna().sum())
    exact_dups = int(raw.duplicated().sum())
    invalid = int((price <= 0).sum())
    zone_strings = sorted(raw["Zone"].astype(str).unique(), key=lambda s: (s.strip().lower(), s))
    date_fmt = raw["Date"].map(detect_date_format)
    non_std_dates = int((date_fmt != "YYYY-MM-DD (ISO)").sum())

    # Outliers: temporary normalisation of zone/date + valid prices only (audit view).
    # IQR is applied to the deviation from the local level (15-day rolling median)
    # so the two-year upward trend is not mistaken for outliers.
    audit = raw.assign(Zone_norm=raw["Zone"].map(normalise_zone), Price=price,
                       Date_parsed=raw["Date"].map(parse_multi_format_date))
    audit = audit[audit["Price"] > 0].sort_values(["Zone_norm", "Date_parsed"], kind="stable")
    out_rows = []
    total_out = 0
    for zone, g in audit.groupby("Zone_norm"):
        resid = g["Price"] - local_level(g["Price"].reset_index(drop=True)).values
        lo, hi = iqr_bounds(resid)
        k = int(((resid < lo) | (resid > hi)).sum())
        total_out += k
        out_rows.append({"Zone": zone, "Lower_Bound_Deviation": round(lo, 2),
                         "Upper_Bound_Deviation": round(hi, 2), "Outliers_Flagged": k})

    # Near-duplicates: same Zone+Date key after normalisation, not exact copies
    keyed = raw.drop_duplicates().assign(
        Zone_norm=raw["Zone"].map(normalise_zone),
        Date_norm=raw["Date"].astype(str).str.strip(),
    )
    near_dup_keys = int(keyed.duplicated(subset=["Zone_norm", "Date_norm"]).sum())

    summary = pd.DataFrame(
        [
            ("Total raw rows collected", n, "100%"),
            ("Missing Egg_Price values", missing, f"{missing / n:.2%}"),
            ("Exact duplicate rows", exact_dups, f"{exact_dups / n:.2%}"),
            ("Invalid entries (price <= 0)", invalid, f"{invalid / n:.2%}"),
            ("Inconsistent Zone-name spellings",
             f"{len(zone_strings)} distinct strings for {len(ZONES)} real zones", "-"),
            ("Non-standard date formats", non_std_dates, f"{non_std_dates / n:.2%}"),
            ("Statistical outliers flagged (IQR, per zone)", total_out, f"{total_out / n:.2%}"),
            ("Near-duplicate Zone+Date keys (surface after exact dedup)", near_dup_keys,
             f"{near_dup_keys / n:.2%}"),
        ],
        columns=["Issue", "Count", "% of Raw Rows"],
    )

    spellings = (raw.assign(Canonical_Zone=raw["Zone"].map(normalise_zone))
                    .groupby(["Canonical_Zone", "Zone"]).size()
                    .reset_index(name="Rows")
                    .rename(columns={"Zone": "Raw_Spelling"}))
    spellings["Raw_Spelling"] = spellings["Raw_Spelling"].map(lambda s: f"'{s}'")

    fmt_table = date_fmt.value_counts().rename_axis("Date_Format").reset_index(name="Rows")

    miss = audit_missing(raw, price)

    return dict(summary=summary, spellings=spellings, formats=fmt_table,
                outliers=pd.DataFrame(out_rows), missing=miss)


def audit_missing(raw: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """Where are the gaps? (zone x year) - shows they are scattered, not blocked."""
    zone = raw["Zone"].map(normalise_zone)
    year = raw["Date"].astype(str).str.extract(r"(\d{4})")[0]
    return (pd.DataFrame({"Zone": zone, "Year": year, "Missing": price.isna()})
              .groupby(["Zone", "Year"])["Missing"].sum().unstack(fill_value=0)
              .reset_index())


def write_report(res: dict) -> None:
    lines = ["# Section 1 - Data Quality Assessment\n",
             "Audit of `data/raw/raw_egg_price.csv` before any cleaning.\n",
             "## Issues identified\n", res["summary"].to_markdown(index=False), "\n",
             "## Zone-name spellings found\n", res["spellings"].to_markdown(index=False), "\n",
             "## Date formats found\n", res["formats"].to_markdown(index=False), "\n",
             "## IQR outliers per zone (raw, valid prices; bounds on deviation from the "
             "15-day rolling median)\n",
             res["outliers"].to_markdown(index=False), "\n",
             "## Missing values by zone and year\n", res["missing"].to_markdown(index=False), "\n",
             "## Documentation of issues\n",
             "- Missing values are spread across zones and years (table above), consistent with "
             "intermittent reporting gaps rather than one lost block.\n",
             "- Duplicates are both exact repeated rows and near-duplicates that share a Zone+Date "
             "key but carry a missing price; the latter only surface after the exact pass.\n",
             "- Invalid entries are zero or negative prices - impossible for a per-100-egg price, "
             "treated as data-entry errors.\n",
             "- Zone spellings differ by casing and leading/trailing whitespace.\n",
             "- A minority of dates use DD-MM-YYYY, DD/MM/YYYY or YYYY.MM.DD.\n",
             "- IQR outliers are NOT treated here: Section 2 cross-checks each one against the "
             "outbreak windows before deciding whether it is an error or a genuine shock.\n"]
    (REPORT_DIR / "s1_data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    step("report saved: outputs/reports/s1_data_quality_report.md")


def main() -> dict:
    banner("SECTION 1 - DATA QUALITY ASSESSMENT")
    raw = pd.read_csv(RAW_EGG, dtype={"Date": str, "Zone": str})
    res = assess(raw)
    print(res["summary"].to_string(index=False))
    save_table(res["summary"], "s1_data_quality_summary")
    save_table(res["spellings"], "s1_zone_spellings")
    save_table(res["formats"], "s1_date_formats")
    save_table(res["outliers"], "s1_outliers_by_zone")
    save_table(res["missing"], "s1_missing_by_zone_year")
    write_report(res)
    return res


if __name__ == "__main__":
    main()
