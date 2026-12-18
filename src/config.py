"""
config.py
---------
Central configuration for the Zone-wise Egg Price Prediction project
(Principles of Data Science - AD23532, Mini Project Review 2).

Every script imports paths and constants from here, so the whole pipeline
can be re-pointed at the live NECC data by changing only this file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SUBSET_DIR = DATA_DIR / "subsets"

OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, SUBSET_DIR, FIG_DIR, TABLE_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Raw source files ------------------------------------------------------------
RAW_EGG = RAW_DIR / "raw_egg_price.csv"
RAW_MAIZE = RAW_DIR / "raw_maize_price.csv"
RAW_DIESEL = RAW_DIR / "raw_diesel_price.csv"
RAW_WEATHER = RAW_DIR / "raw_weather.csv"
RAW_BIRD_FLU = RAW_DIR / "raw_bird_flu_events.csv"

# Processed files -------------------------------------------------------------
CLEANED_EGG = PROCESSED_DIR / "cleaned_egg_price.csv"
INTEGRATED = PROCESSED_DIR / "integrated_dataset.csv"
FEATURES_UNSCALED = PROCESSED_DIR / "feature_engineered_unscaled.csv"
FEATURES_SCALED = PROCESSED_DIR / "feature_engineered_dataset.csv"

# Subsets / views -------------------------------------------------------------
SUBSET_NAMAKKAL = SUBSET_DIR / "namakkal_subset.csv"
SUBSET_FESTIVAL = SUBSET_DIR / "festival_season_subset.csv"

# ---------------------------------------------------------------------------
# Project constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

ZONES = ["Namakkal", "Chennai", "Bengaluru", "Hyderabad", "Mumbai", "Delhi"]

# Collection window: 761 daily observations per zone (6 x 761 = 4,566 rows)
START_DATE = "2024-08-01"
END_DATE = "2026-08-31"

FESTIVAL_MONTHS = [10, 11, 12]          # Oct-Dec festival / winter demand season

# Feature engineering
LAGS = [1, 7, 14, 30]
ROLL_SHORT = 7
ROLL_LONG = 30
TRAIN_FRACTION = 0.80                   # chronological 80 / 20 split
LASSO_ALPHA = 0.05

TARGET = "Egg_Price"

# Plot palette (matches the Review-2 report figures, ordered by zone mean)
ZONE_ORDER_BY_MEAN = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Namakkal"]
ZONE_COLORS = {
    "Mumbai": "#33594B",
    "Delhi": "#52866A",
    "Bengaluru": "#8BA475",
    "Hyderabad": "#B3953B",
    "Chennai": "#A4652E",
    "Namakkal": "#664E40",
}
ACCENT = "#2E5E4E"
ACCENT_2 = "#B8651B"
