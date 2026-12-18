# Section 3 - Data Transformation and Feature Engineering

- Model-ready rows after dropping leading-window nulls: **4,386**

- Chronological split: train up to **2026-04-06**, test after (3,504 / 882 rows)

- Scaler fitted on the training rows only (no look-ahead leakage).

- Rolling features use the price shifted by one day, so they never include the day being predicted.

## Feature catalogue

| Feature            | Type                  |
|:-------------------|:----------------------|
| Maize_Price        | continuous (z-scored) |
| Diesel_Price       | continuous (z-scored) |
| Temperature        | continuous (z-scored) |
| Humidity           | continuous (z-scored) |
| Price_lag1         | continuous (z-scored) |
| Price_lag7         | continuous (z-scored) |
| Price_lag14        | continuous (z-scored) |
| Price_lag30        | continuous (z-scored) |
| Rolling_mean_7     | continuous (z-scored) |
| Rolling_std_7      | continuous (z-scored) |
| Rolling_mean_30    | continuous (z-scored) |
| Month_sin          | continuous (z-scored) |
| Month_cos          | continuous (z-scored) |
| Is_Festival_Season | binary (0/1)          |
| Bird_Flu           | binary (0/1)          |
| Zone_Namakkal      | binary (0/1)          |
| Zone_Chennai       | binary (0/1)          |
| Zone_Bengaluru     | binary (0/1)          |
| Zone_Hyderabad     | binary (0/1)          |
| Zone_Mumbai        | binary (0/1)          |
| Zone_Delhi         | binary (0/1)          |


## LASSO feature selection (alpha = 0.05)

| Feature            |   LASSO_Coefficient | Selected   |
|:-------------------|--------------------:|:-----------|
| Price_lag1         |              20.427 | Retained   |
| Rolling_mean_7     |               5.655 | Retained   |
| Rolling_mean_30    |               3.573 | Retained   |
| Bird_Flu           |               2.135 | Retained   |
| Zone_Mumbai        |               1.563 | Retained   |
| Zone_Namakkal      |              -0.86  | Retained   |
| Zone_Delhi         |               0.78  | Retained   |
| Price_lag30        |               0.732 | Retained   |
| Price_lag14        |               0.459 | Retained   |
| Diesel_Price       |               0.286 | Retained   |
| Is_Festival_Season |               0.109 | Retained   |
| Humidity           |              -0.082 | Retained   |
| Temperature        |              -0.069 | Retained   |
| Month_cos          |              -0.038 | Retained   |
| Month_sin          |              -0.005 | Retained   |


**Dropped (coefficient shrunk to zero):** Maize_Price, Price_lag7, Rolling_std_7, Zone_Chennai, Zone_Hyderabad, Zone_Bengaluru


Illustrative hold-out fit of the LASSO itself: MAE = 5.54 INR, R2 = 0.937. This is a feature-selection pass, not the final model.
