"""
app.py - Zone-wise Egg Price Forecaster (end-to-end product for Review 3)

Run:   streamlit run app.py

The app loads the final model saved by the Review-3 pipeline and lets a user
  1. pick a zone and a horizon and get a day-by-day price forecast,
  2. try what-if assumptions (feed price, diesel price, outbreak),
  3. inspect how the model performed on the unseen test period,
  4. compare every model that was built.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from config import ZONES  # noqa: E402
from forecast import FINAL_MODEL, forecast_zone, load_final, load_history  # noqa: E402
from modeling import PRED_DIR, R3_TABLE_DIR  # noqa: E402

st.set_page_config(page_title="Egg Price Forecaster", page_icon="🥚", layout="wide")

GREEN, ORANGE, GREY = "#2E5E4E", "#eb6834", "#8c8b85"


def _wide(fn, *args, **kwargs):
    """Full-width chart/table on both old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


@st.cache_resource
def get_model():
    return load_final()


@st.cache_data
def get_history():
    return load_history()


@st.cache_data
def get_tables():
    comp = pd.read_csv(R3_TABLE_DIR / "r3_model_comparison.csv")
    test = pd.read_csv(PRED_DIR / "test_predictions.csv", parse_dates=["Date"])
    imp = pd.read_csv(R3_TABLE_DIR / "r3_feature_importance.csv")
    return comp, test, imp


if not FINAL_MODEL.exists():
    st.error("No trained model found. Run `python run_review3.py` first, then restart the app.")
    st.stop()

try:
    model, card = get_model()
    history = get_history()
    comp, test, imp = get_tables()
except Exception as exc:  # e.g. model saved with a different scikit-learn version
    st.error("The saved model or result tables could not be loaded on this machine "
             f"({type(exc).__name__}). Run `python run_review3.py` once to rebuild them, "
             "then restart the app.")
    st.stop()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Forecast settings")
zone = st.sidebar.selectbox("Zone", ZONES, index=0)
days = st.sidebar.slider("Days ahead", 1, 14, 7)
st.sidebar.markdown("**What-if assumptions**")
maize = st.sidebar.slider("Maize (feed) price change, %", -15, 15, 0)
diesel = st.sidebar.slider("Diesel price change, %", -15, 15, 0)
outbreak = st.sidebar.checkbox("Bird-flu outbreak active in this zone")
st.sidebar.caption("Future feed, fuel and weather values are unknown, so the last observed values "
                   "are carried forward. The sliders shift those assumptions.")

# ----------------------------------------------------------------------------- header
st.title("Zone-wise Egg Price Forecaster")
st.caption(f"AD23532 Principles of Data Science - Mini Project Review 3 · Final model: "
           f"**{card['final_model']}** · trained on {card['trained_on']}")

hist = history[history["Zone"] == zone].sort_values("Date")
last_date, last_price = hist["Date"].iloc[-1], hist["Egg_Price"].iloc[-1]
fc = forecast_zone(model, history, zone, days, maize_change_pct=maize, diesel_change_pct=diesel,
                   outbreak=outbreak)
mae_h = {int(k): v for k, v in card["horizon_mae"].items()}
fc["Band"] = fc["Horizon"].map(lambda h: 1.6 * mae_h.get(h, max(mae_h.values())))  # ~80% of errors
fc["Low"], fc["High"] = fc["Forecast"] - fc["Band"], fc["Forecast"] + fc["Band"]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Last price ({last_date:%d %b %Y})", f"₹{last_price:,.2f}")
c2.metric("Next-day forecast", f"₹{fc['Forecast'].iloc[0]:,.2f}",
          f"{fc['Forecast'].iloc[0] - last_price:+.2f}")
c3.metric(f"Day-{days} forecast", f"₹{fc['Forecast'].iloc[-1]:,.2f}",
          f"{fc['Forecast'].iloc[-1] - last_price:+.2f}")
c4.metric("Typical next-day error (test MAE)", f"₹{card['test_metrics']['MAE']:.2f}",
          f"{card['skill_vs_naive_%']:.1f}% better than naive", delta_color="off")
st.caption("Prices are in ₹ per 100 eggs.")

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Back-test", "Model comparison", "About the model"])

# ----------------------------------------------------------------------------- forecast
with tab1:
    recent = hist.tail(60)[["Date", "Egg_Price"]].rename(columns={"Egg_Price": "Price"})
    recent["Series"] = "Actual"
    line_fc = pd.concat([recent.tail(1).assign(Series="Forecast"),
                         fc[["Date", "Forecast"]].rename(columns={"Forecast": "Price"})
                         .assign(Series="Forecast")])
    lo = min(recent["Price"].min(), fc["Low"].min()) - 5
    hi = max(recent["Price"].max(), fc["High"].max()) + 5
    y = alt.Y("Price:Q", title="₹ per 100 eggs", scale=alt.Scale(domain=[lo, hi]))
    band = alt.Chart(fc).mark_area(opacity=0.18, color=ORANGE).encode(
        x=alt.X("Date:T", axis=alt.Axis(format="%d %b")), y=alt.Y("Low:Q", scale=alt.Scale(domain=[lo, hi]), title="₹ per 100 eggs"),
        y2="High:Q")
    lines = alt.Chart(pd.concat([recent, line_fc])).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b")), y=y,
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Forecast"],
                                                    range=[GREEN, ORANGE]), title=None),
        tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Price:Q", format=".2f"), "Series:N"])
    _wide(st.altair_chart, (band + lines).properties(height=380))
    st.caption("Shaded band: range that contained about 80% of back-tested errors at each horizon "
               "(approximate).")

    show = fc.assign(Date=fc["Date"].dt.strftime("%a %d %b %Y"))[
        ["Date", "Horizon", "Forecast", "Low", "High"]].round(2)
    show.columns = ["Date", "Days ahead", "Forecast (₹)", "Likely low (₹)", "Likely high (₹)"]
    _wide(st.dataframe, show, hide_index=True)
    st.download_button("Download forecast (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name=f"egg_price_forecast_{zone}.csv", mime="text/csv")

# ----------------------------------------------------------------------------- back-test
with tab2:
    pred_col = next(c for c in test.columns if c.startswith(card["final_model"]) and "Tuned" in c)
    t = test[test["Zone"] == zone]
    err = (t[pred_col] - t["Actual"]).abs()
    naive_col = next(c for c in test.columns if c.startswith("Naive"))
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE in this zone", f"₹{err.mean():.2f}")
    m2.metric("Naive MAE in this zone", f"₹{(t[naive_col] - t['Actual']).abs().mean():.2f}")
    m3.metric("Forecasts within ₹10", f"{100 * (err <= 10).mean():.0f}%")
    long = pd.concat([t[["Date", "Actual"]].rename(columns={"Actual": "Price"}).assign(Series="Actual"),
                      t[["Date", pred_col]].rename(columns={pred_col: "Price"})
                      .assign(Series="Next-day forecast")])
    _wide(st.altair_chart, alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b")),
        y=alt.Y("Price:Q", title="₹ per 100 eggs", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Next-day forecast"],
                                                    range=[GREEN, ORANGE]), title=None),
        tooltip=["Date:T", alt.Tooltip("Price:Q", format=".2f"), "Series:N"]).properties(height=380))
    st.caption(f"Unseen test period {t['Date'].min():%d %b %Y} to {t['Date'].max():%d %b %Y}: each "
               "point was forecast one day ahead by a model trained only on earlier data.")

# ----------------------------------------------------------------------------- comparison
with tab3:
    view = comp[["Model", "CV_MAE", "Test_MAE", "Test_RMSE", "Test_R2", "Test_MAPE_%",
                 "Test_skill_vs_naive_%"]].sort_values("Test_MAE")
    view.columns = ["Model", "CV MAE", "Test MAE", "Test RMSE", "Test R²", "Test MAPE %",
                    "Skill vs naive %"]
    _wide(st.dataframe, view.round(3), hide_index=True)
    _wide(st.altair_chart, alt.Chart(view).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("Test MAE:Q", title="Hold-out test MAE (₹ per 100 eggs)"),
        y=alt.Y("Model:N", sort="x", title=None),
        color=alt.condition(alt.datum.Model == card["final_model"], alt.value(GREEN), alt.value(GREY)),
        tooltip=["Model", alt.Tooltip("Test MAE:Q", format=".3f")]).properties(height=260))
    st.caption("The final model (highlighted) was chosen on cross-validated MAE; the test set only "
               "confirms it.")

# ----------------------------------------------------------------------------- about
with tab4:
    a, b = st.columns(2)
    with a:
        st.subheader("Model card")
        st.markdown(f"- **Model:** {card['final_model']}\n"
                    f"- **Configuration:** {card['configuration']}\n"
                    f"- **Selection rule:** {card['selection_rule']}\n"
                    f"- **CV MAE:** {card['cv_mae']:.3f} ± {card['cv_mae_std']:.3f}\n"
                    f"- **Test MAE / RMSE / R²:** {card['test_metrics']['MAE']:.3f} / "
                    f"{card['test_metrics']['RMSE']:.3f} / {card['test_metrics']['R2']:.4f}\n"
                    f"- **Trained on:** {card['trained_on']}")
        st.info("This build runs on the matched-structure working dataset used in Reviews 2 and 3. "
                "Replace data/raw with NECC records and re-run the pipeline to retrain.")
    with b:
        st.subheader("Most important features")
        top = imp.sort_values("Model_importance", ascending=False).head(10)
        _wide(st.altair_chart, alt.Chart(top).mark_bar(cornerRadiusEnd=4, color=GREEN).encode(
            x=alt.X("Model_importance:Q", title="Share of model importance"),
            y=alt.Y("Feature:N", sort="-x", title=None)).properties(height=300))
