"""
utils.py
--------
Small helpers shared by every section script: console banners, table
saving, the multi-format date parser, zone-name normalisation, IQR bounds,
outbreak-window lookup and the common plot style.
"""

from __future__ import annotations

import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # headless-safe; figures are written to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import TABLE_DIR, ZONES


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def step(msg: str) -> None:
    print(f"  -> {msg}")


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    """Save a result table to outputs/tables/<name>.csv."""
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    step(f"table saved: outputs/tables/{path.name}")


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------
_DATE_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y.%m.%d"]
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_iso_date(value) -> bool:
    return isinstance(value, str) and bool(_ISO_RE.match(value.strip()))


def parse_multi_format_date(value):
    """Parse ISO, DD-MM-YYYY, DD/MM/YYYY and YYYY.MM.DD strings.

    Returns pd.NaT for anything that matches none of the formats, so failed
    parses can be counted rather than silently guessed.
    """
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text, fmt))
        except ValueError:
            continue
    return pd.NaT


_CANONICAL = {z.lower(): z for z in ZONES}


def normalise_zone(value) -> str:
    """Trim whitespace, collapse inner spaces and title-case to a canonical zone."""
    text = re.sub(r"\s+", " ", str(value)).strip().lower()
    return _CANONICAL.get(text, text.title())


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


LOCAL_WINDOW = 15  # days, centred rolling median used as the local price level


def local_level(series: pd.Series, window: int = LOCAL_WINDOW) -> pd.Series:
    """Robust local price level: centred rolling median (spike-resistant).

    Egg prices trend upward over the two years, so an IQR computed on raw
    prices mixes trend with error. Outliers are therefore judged on the
    deviation of each price from this local level (a detrended residual).
    """
    return series.rolling(window, center=True, min_periods=3).median()


def in_outbreak_window(dates: pd.Series, zones: pd.Series, events: pd.DataFrame) -> pd.Series:
    """Boolean mask: True where (Date, Zone) falls inside any outbreak window."""
    flag = pd.Series(False, index=dates.index)
    for ev in events.itertuples(index=False):
        hit = (zones == ev.Zone) & (dates >= ev.Start_Date) & (dates <= ev.End_Date)
        flag |= hit
    return flag


def load_events(path) -> pd.DataFrame:
    ev = pd.read_csv(path)
    ev["Start_Date"] = pd.to_datetime(ev["Start_Date"])
    ev["End_Date"] = pd.to_datetime(ev["End_Date"])
    return ev


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.edgecolor": "#CCCCCC",
            "grid.color": "#DDDDDD",
        }
    )


def rounded(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].round(n)
    return out
