# Section 6 - Key Insights and Interpretation

_All figures below are computed by `src/s6_insights.py` from the integrated dataset._

## Major findings from EDA

1. **Strong zone-wise price gap.** Mumbai is the most expensive zone
   (mean INR 578.06 / 100 eggs) and Namakkal the cheapest
   (mean INR 495.35) - a gap of **INR 82.71**. A single
   national average would hide these regional differences, supporting the zone-wise
   approach proposed in Review 1.

2. **Expensive zones also swing more.** Mumbai is the most volatile zone
   (std ~ INR 21.98) while Bengaluru is the most stable
   (std ~ INR 13.72). This matters for interval / uncertainty estimates
   in later modelling.

3. **Feed and fuel are genuine but partial drivers.** Egg price correlates moderately
   with Maize_Price (r = 0.400) and Diesel_Price
   (r = 0.336). Maize and Diesel are strongly correlated with each other
   (r = 0.767), so giving both full weight in one model is
   largely redundant.

4. **Raw weather is a weak predictor.** Temperature r = -0.123,
   Humidity r = -0.129. Weather matters more through the encoded seasonal
   signals (Month_sin/cos, Is_Festival_Season) than as raw readings.

5. **Trend must be removed before judging seasonality.** The raw month-wise average
   (Fig. 4) looks almost flat (max-min spread only INR 27.97, peaking in
   Jul) because it is confounded by the **~9.59%**
   multi-year upward trend. The Namakkal decomposition (Fig. 9) removes the trend and shows
   a festival-season uplift of **+INR 5.45** on average in
   Oct-Dec (peak month Nov) and a dip of
   **INR -4.82** in Aug-Sep. Across all zones, detrended Oct-Dec
   prices sit INR 5.67 above the rest of the year.

6. **Strong persistence.** ACF (Fig. 10) is 0.954 at lag 1 and still
   0.641 at lag 40 - a very slow decay - while PACF is
   0.954 at lag 1 and 0.150 at lag 2 before dropping
   towards the confidence band (first significant lags: 1, 2, 3, 4). This is the signature
   of a trending, persistent series and supports lag/rolling features and models with
   explicit temporal dependence (SARIMAX, LSTM/GRU).

7. **Outbreak shocks carry information that correlation hides.** Namakkal's 30-day
   rolling volatility (Fig. 8) peaks at INR 18.67 after outbreak
   windows versus a baseline median of INR 6.00, yet the linear
   correlation of Bird_Flu with price is only r = -0.017 because shocks are
   short, large and roughly balanced in direction.

## Implications for model selection (next stage)

- The LASSO pass (Section 3) ranks **Price_lag1, Rolling_mean_7, Rolling_mean_30, Bird_Flu** highest, and the ACF decays slowly, so
  models should use recent history explicitly: **SARIMAX** as the statistical baseline and
  **Random Forest / LightGBM** on the engineered lag + rolling feature set.
- The trend-adjusted seasonal component justifies keeping Month_sin / Month_cos and
  Is_Festival_Season in every model, and supports trying **LSTM / GRU**, which can learn
  trend and seasonality jointly.
- Zone-level differences in both mean and volatility support **zone-wise (or
  zone-as-feature) modelling** over a single pooled national model through Review 3.
- Features LASSO shrank to zero: Maize_Price, Price_lag7, Rolling_std_7, Zone_Chennai, Zone_Hyderabad, Zone_Bengaluru.
