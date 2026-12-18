"""
s0_generate_dataset.py
----------------------
Section 0 - Dataset used for this review.

Builds the representative *working dataset* described in Section 0 of the
Review-2 report: NECC-style zone-wise daily egg prices for six zones plus
four supporting sources (Agmarknet-style maize price, PPAC-style diesel
price, IMD-style weather and DAHD-style bird-flu outbreak windows).

The raw egg file is deliberately written with the same data-quality
problems that real scraped data has, in exactly the counts reported in
Section 1:

    total raw rows ............... 4,621
    missing Egg_Price ............   159  (incl. 4 near-duplicate copies)
    exact duplicate rows .........    51
    invalid prices (<= 0) ........    13
    zone-name spellings ..........    24 distinct strings for 6 zones
    non-standard date formats ....    45

The generator is seeded, so every run produces byte-identical files.
When verified NECC records arrive, replace the files in data/raw/ with the
live data (same column names) and skip this script - nothing else changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    END_DATE,
    RANDOM_SEED,
    RAW_BIRD_FLU,
    RAW_DIESEL,
    RAW_EGG,
    RAW_MAIZE,
    RAW_WEATHER,
    START_DATE,
    ZONES,
)
from utils import banner, step

# ---------------------------------------------------------------------------
# Generator parameters
# ---------------------------------------------------------------------------
# base price on day 0, total rise over the window, AR(1) noise sd, seasonal amplitude
ZONE_PARAMS = {
    "Namakkal":  dict(base=464.5, rise=61.0, sigma=5.0, amp=1.00),
    "Chennai":   dict(base=501.5, rise=41.0, sigma=5.6, amp=0.85),
    "Bengaluru": dict(base=508.5, rise=42.0, sigma=4.2, amp=0.70),
    "Hyderabad": dict(base=500.5, rise=47.0, sigma=6.2, amp=0.95),
    "Mumbai":    dict(base=545.0, rise=61.0, sigma=9.4, amp=1.10),
    "Delhi":     dict(base=538.5, rise=50.0, sigma=6.2, amp=1.05),
}

# DAHD-style outbreak / shock windows: (zone, start, end, kind, effect)
#   kind = "level" -> price held at a fixed level; "shift" -> price shifted by effect
OUTBREAKS = [
    ("Namakkal",  "2024-10-01", "2024-10-20", "level", 441.15),
    ("Delhi",     "2024-12-08", "2024-12-26", "shift", +50.0),
    ("Mumbai",    "2025-03-30", "2025-04-07", "shift", +58.0),
    ("Chennai",   "2025-05-12", "2025-05-16", "shift", +74.0),
    ("Hyderabad", "2025-09-08", "2025-09-26", "shift", -31.0),
    ("Namakkal",  "2025-11-01", "2025-11-21", "shift", +31.0),
    ("Mumbai",    "2026-03-18", "2026-03-22", "shift", +50.0),
    ("Hyderabad", "2026-04-08", "2026-04-18", "shift", -42.0),
]

N_ENTRY_ERRORS = 93      # isolated data-entry spikes outside outbreak windows
N_MISSING = 155           # + 4 near-duplicate NaN copies = 159 missing
N_NEAR_DUP = 4
N_EXACT_DUP = 51
N_INVALID = 13
N_BAD_DATES_PER_FMT = 15  # x 3 formats = 45


def seasonal_profile(day_of_year: np.ndarray) -> np.ndarray:
    """Festival/winter uplift (Oct-Dec) and monsoon-end dip (Aug-Sep), INR."""
    d = day_of_year.astype(float)
    uplift = 11.0 * np.exp(-(((d - 318) / 32.0) ** 2))
    dip = -9.0 * np.exp(-(((d - 240) / 22.0) ** 2))
    summer = 3.0 * np.exp(-(((d - 190) / 25.0) ** 2))
    return uplift + dip + summer


def ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    eps = rng.normal(0.0, sigma, n)
    out = np.empty(n)
    out[0] = eps[0] / np.sqrt(1 - phi**2)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


# ---------------------------------------------------------------------------
# 1. Clean "true" series
# ---------------------------------------------------------------------------
def build_clean_egg(rng, dates: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(dates)
    t = np.arange(n) / (n - 1)
    doy = dates.dayofyear.values
    frames = []
    for zone in ZONES:
        p = ZONE_PARAMS[zone]
        price = (
            p["base"]
            + p["rise"] * t
            + p["amp"] * seasonal_profile(doy)
            + ar1(rng, n, phi=0.55, sigma=p["sigma"])
        )
        frames.append(pd.DataFrame({"Date": dates, "Zone": zone, "Egg_Price": price}))
    egg = pd.concat(frames, ignore_index=True)

    for zone, start, end, kind, effect in OUTBREAKS:
        m = (egg["Zone"] == zone) & egg["Date"].between(start, end)
        if kind == "level":
            egg.loc[m, "Egg_Price"] = effect
        else:
            k = int(m.sum())
            # ramp in / hold / ramp out so shocks look like real market moves
            shape = np.minimum(1.0, np.minimum(np.arange(1, k + 1), np.arange(k, 0, -1)) / 2.0)
            egg.loc[m, "Egg_Price"] += effect * shape
    egg["Egg_Price"] = egg["Egg_Price"].round(2)
    return egg


def build_supporting(rng, dates: pd.DatetimeIndex):
    n = len(dates)
    t = np.arange(n) / (n - 1)
    doy = dates.dayofyear.values

    # Maize (INR / quintal): upward drift + lean-season high (Jun-Aug) + noise
    maize_season = 30.0 * np.cos(2 * np.pi * (doy - 290) / 365.25)
    maize = 2155.0 + 292.0 * t + maize_season + ar1(rng, n, phi=0.85, sigma=10.0)
    maize = np.round(maize, 1)

    # Diesel (INR / litre): shares the cost cycle with maize, revised weekly
    z_m = (maize - maize.mean()) / maize.std()
    indep = ar1(rng, n, phi=0.97, sigma=0.25)
    indep = (indep - indep.mean()) / indep.std()
    diesel = 91.13 + 0.72 * (0.76 * z_m + np.sqrt(1 - 0.76**2) * indep)
    diesel = pd.Series(diesel).groupby(np.arange(n) // 7).transform("mean").values
    diesel = np.round(diesel, 2)

    # Weather per zone (IMD-style daily readings)
    temp_params = {  # mean, amplitude, peak day-of-year
        "Namakkal": (30.2, 4.4, 130), "Chennai": (30.6, 4.2, 150),
        "Bengaluru": (24.8, 3.4, 110), "Hyderabad": (28.0, 6.0, 135),
        "Mumbai": (27.4, 3.0, 130), "Delhi": (25.6, 12.2, 160),
    }
    hum_params = {  # mean, monsoon amplitude
        "Namakkal": (55.0, 10.0), "Chennai": (65.0, 8.0), "Bengaluru": (58.0, 13.0),
        "Hyderabad": (49.0, 15.0), "Mumbai": (68.0, 17.0), "Delhi": (43.0, 15.0),
    }
    weather = []
    for zone in ZONES:
        tm, ta, tp = temp_params[zone]
        temp = tm + ta * np.cos(2 * np.pi * (doy - tp) / 365.25) + ar1(rng, n, 0.6, 1.1)
        hm, ha = hum_params[zone]
        hum = hm + ha * np.exp(-(((doy - 215) / 45.0) ** 2)) - 14.0 * (t - 0.5) \
            + ar1(rng, n, 0.6, 3.8) - ha * 0.35
        weather.append(pd.DataFrame({
            "Date": dates, "Zone": zone,
            "Temperature": np.round(np.clip(temp, 13.4, 41.0), 1),
            "Humidity": np.round(np.clip(hum, 25, 88), 1),
        }))
    weather = pd.concat(weather, ignore_index=True)

    maize_df = pd.DataFrame({"Date": dates, "Maize_Price": maize})
    diesel_df = pd.DataFrame({"Date": dates, "Diesel_Price": diesel})

    # Supporting sources carry their own small gaps (cleaned in Section 4)
    maize_df.loc[rng.choice(n, 15, replace=False), "Maize_Price"] = np.nan
    diesel_df.loc[rng.choice(n, 8, replace=False), "Diesel_Price"] = np.nan
    for col in ("Temperature", "Humidity"):
        weather.loc[rng.choice(len(weather), 60, replace=False), col] = np.nan

    events = pd.DataFrame(
        [
            {
                "Event_ID": f"EV{i + 1:02d}",
                "Zone": z,
                "Start_Date": s,
                "End_Date": e,
                "Event_Type": "Avian influenza / disease-related market shock",
                "Price_Direction": "down" if (k == "level" or eff < 0) else "up",
            }
            for i, (z, s, e, k, eff) in enumerate(OUTBREAKS)
        ]
    )
    return maize_df, diesel_df, weather, events


# ---------------------------------------------------------------------------
# 2. Inject real-world data-quality problems into the raw egg file
# ---------------------------------------------------------------------------
def make_raw_egg(rng, egg: pd.DataFrame) -> pd.DataFrame:
    raw = egg.copy()
    raw["Date"] = raw["Date"].dt.strftime("%Y-%m-%d")
    n = len(raw)

    outbreak_mask = np.zeros(n, dtype=bool)
    for zone, start, end, *_ in OUTBREAKS:
        outbreak_mask |= ((egg["Zone"] == zone) & egg["Date"].between(start, end)).values
    # keep the first/last 3 days of each zone untouched so edges stay clean
    pos = egg.groupby("Zone").cumcount().values
    edge = (pos < 3) | (pos > 757)
    pool = np.flatnonzero(~outbreak_mask & ~edge)
    rng.shuffle(pool)

    it = iter(pool)
    take = lambda k: np.array([next(it) for _ in range(k)])  # noqa: E731

    # a) isolated data-entry spikes (to be caught by the IQR + outbreak check)
    idx = take(N_ENTRY_ERRORS)
    factor = np.where(rng.random(len(idx)) < 0.55,
                      rng.uniform(1.13, 1.24, len(idx)),
                      rng.uniform(0.80, 0.88, len(idx)))
    raw.loc[idx, "Egg_Price"] = (raw.loc[idx, "Egg_Price"] * factor).round(2)

    # b) invalid entries: zero or negative prices
    idx = take(N_INVALID)
    raw.loc[idx, "Egg_Price"] = np.where(rng.random(N_INVALID) < 0.6, 0.0,
                                         -raw.loc[idx, "Egg_Price"].values)

    # c) missing readings
    raw.loc[take(N_MISSING), "Egg_Price"] = np.nan

    # d) non-standard date formats (15 each)
    fmts = ["%d-%m-%Y", "%d/%m/%Y", "%Y.%m.%d"]
    for fmt in fmts:
        idx = take(N_BAD_DATES_PER_FMT)
        raw.loc[idx, "Date"] = pd.to_datetime(raw.loc[idx, "Date"]).dt.strftime(fmt)

    # e) inconsistent zone spellings: 3 variants per zone -> 18 + 6 canonical = 24
    zone_variants = {z: [f" {z.upper()} ", z.lower(), f"{z} "] for z in ZONES}
    for zone, variants in zone_variants.items():
        zone_rows = np.flatnonzero(raw["Zone"].values == zone)
        chosen = rng.choice(zone_rows, 60, replace=False)
        for j, r in enumerate(chosen):
            raw.at[r, "Zone"] = variants[j % 3]

    # f) near-duplicates: same Zone+Date key, second copy lost its price
    near_src = take(N_NEAR_DUP)
    near = raw.loc[near_src].copy()
    near["Egg_Price"] = np.nan

    # g) exact duplicate rows (sources drawn from rows with a valid price)
    valid_rows = np.flatnonzero(raw["Egg_Price"].fillna(-1).values > 0)
    dup_src = rng.choice(valid_rows, N_EXACT_DUP, replace=False)
    dups = raw.loc[dup_src].copy()

    # re-insert copies right after their originals (as a scraper would emit them)
    raw["_order"] = np.arange(n, dtype=float)
    near["_order"] = near_src + 0.5
    dups["_order"] = dup_src + 0.25
    raw = (pd.concat([raw, near, dups])
             .sort_values("_order", kind="stable")
             .drop(columns="_order")
             .reset_index(drop=True))
    return raw[["Date", "Zone", "Egg_Price"]]


def main() -> None:
    banner("SECTION 0 - Building the working dataset (seeded, reproducible)")
    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    egg = build_clean_egg(rng, dates)
    maize, diesel, weather, events = build_supporting(rng, dates)
    raw_egg = make_raw_egg(rng, egg)

    raw_egg.to_csv(RAW_EGG, index=False)
    maize.assign(Date=maize["Date"].dt.strftime("%Y-%m-%d")).to_csv(RAW_MAIZE, index=False)
    diesel.assign(Date=diesel["Date"].dt.strftime("%Y-%m-%d")).to_csv(RAW_DIESEL, index=False)
    weather.assign(Date=weather["Date"].dt.strftime("%Y-%m-%d")).to_csv(RAW_WEATHER, index=False)
    events.to_csv(RAW_BIRD_FLU, index=False)

    step(f"window: {dates[0].date()} -> {dates[-1].date()} ({len(dates)} days x {len(ZONES)} zones)")
    step(f"raw_egg_price.csv ........ {len(raw_egg):,} rows")
    step(f"raw_maize_price.csv ...... {len(maize):,} rows")
    step(f"raw_diesel_price.csv ..... {len(diesel):,} rows")
    step(f"raw_weather.csv .......... {len(weather):,} rows")
    step(f"raw_bird_flu_events.csv .. {len(events)} outbreak windows")


if __name__ == "__main__":
    main()
