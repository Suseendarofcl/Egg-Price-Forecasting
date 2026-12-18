# Zone-wise Egg Price Prediction in India using Machine Learning
### Mini Project – Review 3: Model Building and Comparison Analysis

| | |
|---|---|
| Course | AD23532 – Principles of Data Science (Lab Oriented Theory) |
| Institution | Rajalakshmi Engineering College |
| Degree / Batch | B.Tech. AI & DS · 2024–2028 · Semester V |
| Team | Suseendar Hari Krishnan (241801286), Viswesh RK, Lakshan S |

This project folder holds the complete pipeline: the Review-2 data work (cleaning, integration,
features, EDA) and the Review-3 modelling work (six models, tuning, comparison, final model, app).

**Final model: tuned Random Forest** — cross-validated MAE ₹5.49, hold-out test MAE ₹5.52,
RMSE ₹7.38, R² 0.937 (₹ per 100 eggs), 8.2% better than persistence one day ahead and 15–21% better
at 2–14 days. The technical report is in `report/`.

---

## Quick start (VS Code)

1. **Open this folder** in VS Code (File → Open Folder…). You should see `run_review3.py` at the top
   level of the Explorer — if you see another folder with the same name instead, open that inner one.
2. **Install** (Terminal → New Terminal):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. **Run the modelling pipeline** (about 4–7 minutes):
   ```bash
   python run_review3.py
   ```
4. **Open the forecasting app**:
   ```bash
   streamlit run app.py
   ```
   or get a forecast in the terminal: `python src/forecast.py --zone Namakkal --days 7`

Everything is already run and saved in this folder, so the app works straight after step 2. If the
app says the saved model could not be loaded (it was saved with a different scikit-learn version),
run step 3 once and restart it.

All of these are also in **Run and Debug** (Ctrl+Shift+D) as "REVIEW 3 – …" entries.

| Command | What it does |
|---|---|
| `python run_review3.py` | Review 3 steps 1–5 (GRU results come from the cached run) |
| `python run_review3.py --retrain-gru` | Same, and retrains the GRU (needs `pip install -r requirements-gru.txt`, + ~4 min) |
| `python run_review3.py --from-raw` | Re-runs the Review-2 data pipeline first, then Review 3 |
| `python run_all.py` | Review-2 pipeline only (see `docs/README_Review2.md`) |

---

## What each Review-3 step does

| Step | Script | Deliverable covered |
|---|---|---|
| 1 | `src/m1_prepare_model_data.py` | Leak-free modelling dataset, chronological 80/20 split, 5 CV folds |
| 2 | `src/m2_train_models.py` | Model development — six models with default settings, CV + test |
| 3 | `src/m3_tune_models.py` | Hyperparameter tuning and optimisation (Grid / Randomized search) |
| 4 | `src/m4_evaluate_compare.py` | Evaluation (MAE, MSE, RMSE, R²) and performance comparison |
| 5 | `src/m5_final_model.py` | Final model selection, explanation, horizon back-test, saved model |
| – | `app.py`, `src/forecast.py` | End-to-end product: Streamlit app and command-line forecaster |

Shared modules: `src/modeling.py` (features, CV splitter, metrics), `src/model_zoo.py` (model
definitions and the common train/validate routine), `src/gru_model.py` (GRU network).

## Models compared

| Model | Family | Tuned with |
|---|---|---|
| Naive (persistence) | Benchmark | – |
| Ridge Regression | Regularised linear | GridSearchCV |
| SARIMAX | Statistical time series (per zone) | (p,d,q) order search |
| Random Forest | Bagged trees | RandomizedSearchCV |
| LightGBM | Gradient-boosted trees | RandomizedSearchCV |
| GRU | Recurrent neural network | Grid on a validation split, early stopping |

## Where the results are

```
report/                         Review-3 technical report (.docx and .pdf)
notebooks/Review3_Model_Building.ipynb   executed walkthrough
models/final_model.joblib       deployed model (refit on all data) + model_card.json
outputs/tables_review3/         r3_model_comparison, r3_default_vs_tuned, r3_dm_test, r3_search_* …
outputs/figures_review3/        r3_fig01 … r3_fig10
outputs/predictions/            test and cross-validation predictions of every model
data/processed/model_dataset.csv   4,386 rows × 26 features used for modelling
```

## Method notes

- **No look-ahead.** Every feature for day t uses data up to day t−1 (price lags, rolling
  statistics and the feed / fuel / weather / outbreak drivers are all lagged). The split is
  chronological and cross-validation is expanding-window, cut by date.
- **The test set is never used to choose anything.** Tuning and final selection use
  cross-validated MAE; the hold-out test only confirms the choice.
- **Stationary target.** Tree models cannot predict a price above the range seen in training, so
  they learn the change from yesterday's price instead of the price level.
- **GRU cache.** TensorFlow is optional. The GRU run is stored in `models/cache/` so the comparison
  is complete without it; `--retrain-gru` trains it again.
- **Dataset.** As in Review 2, results are on the matched-structure working dataset (NECC access
  pending). Put live files in `data/raw/` and run `python run_review3.py --from-raw`.
- Seeds are fixed (42). Tested with Python 3.11, pandas 3.0, scikit-learn 1.8, LightGBM 4.7,
  statsmodels 0.15; other versions may differ in the last decimal.
