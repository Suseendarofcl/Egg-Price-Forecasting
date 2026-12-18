# Section 5 - Exploratory Data Analysis

## Descriptive statistics (integrated dataset)

| Column       |   Count |    Mean |   Std |     Min |     25% |     50% |     75% |     Max |
|:-------------|--------:|--------:|------:|--------:|--------:|--------:|--------:|--------:|
| Egg_Price    |    4566 |  535.81 | 33.15 |  441.15 |  514.1  |  532.83 |  557.51 |  647.74 |
| Maize_Price  |    4566 | 2298.92 | 86.01 | 2104.5  | 2216.6  | 2316.4  | 2362.5  | 2497.8  |
| Diesel_Price |    4566 |   91.13 |  0.72 |   89.74 |   90.53 |   91.14 |   91.61 |   92.86 |
| Temperature  |    4566 |   27.75 |  5.09 |   13.4  |   24.7  |   27.8  |   31.4  |   40.8  |
| Humidity     |    4566 |   54.98 | 11.46 |   25    |   46.7  |   55.2  |   63.2  |   88    |


## Zone summary

| Zone      |   Mean |   Std |    Min |   Median |    Max |   CV_% |
|:----------|-------:|------:|-------:|---------:|-------:|-------:|
| Mumbai    | 578.06 | 21.98 | 518.22 |   577.83 | 647.74 |   3.8  |
| Delhi     | 565.25 | 17.85 | 516.6  |   565.71 | 614.09 |   3.16 |
| Bengaluru | 529.09 | 13.72 | 496.06 |   528.22 | 559.94 |   2.59 |
| Hyderabad | 524.24 | 16.8  | 476.03 |   524.68 | 566.56 |   3.21 |
| Chennai   | 522.87 | 14.93 | 485.25 |   522.14 | 590.53 |   2.86 |
| Namakkal  | 495.35 | 21.5  | 441.15 |   494.97 | 552.75 |   4.34 |


## Correlation matrix

| Variable     |   Egg_Price |   Maize_Price |   Diesel_Price |   Temperature |   Humidity |   Bird_Flu |
|:-------------|------------:|--------------:|---------------:|--------------:|-----------:|-----------:|
| Egg_Price    |       1     |         0.4   |          0.336 |        -0.123 |     -0.129 |     -0.017 |
| Maize_Price  |       0.4   |         1     |          0.767 |         0.106 |     -0.264 |     -0.039 |
| Diesel_Price |       0.336 |         0.767 |          1     |        -0.005 |     -0.313 |     -0.003 |
| Temperature  |      -0.123 |         0.106 |         -0.005 |         1     |      0.088 |     -0.074 |
| Humidity     |      -0.129 |        -0.264 |         -0.313 |         0.088 |      1     |     -0.06  |
| Bird_Flu     |      -0.017 |        -0.039 |         -0.003 |        -0.074 |     -0.06  |      1     |


## Figures

**Fig. 1** - Distribution of Egg Price (all zones, all dates).

![Fig 1](../figures/fig01_price_distribution.png)

**Fig. 2** - Egg price spread by zone (box plot); zones ordered by mean price.

![Fig 2](../figures/fig02_price_by_zone_boxplot.png)

**Fig. 3** - Average egg price by zone.

![Fig 3](../figures/fig03_avg_price_by_zone.png)

**Fig. 4** - Average egg price by calendar month (raw, not trend-adjusted).

![Fig 4](../figures/fig04_avg_price_by_month.png)

**Fig. 5** - Maize (feed) price vs egg price, coloured by zone (35% sample for legibility).

![Fig 5](../figures/fig05_maize_vs_egg_scatter.png)

**Fig. 6** - Correlation heatmap across price, cost, weather and outbreak variables.

![Fig 6](../figures/fig06_correlation_heatmap.png)

**Fig. 7** - Zone-wise egg price trend, Aug 2024 - Aug 2026.

![Fig 7](../figures/fig07_zone_price_trend.png)

**Fig. 8** - 30-day rolling volatility (std. dev.), Namakkal - shaded bands are outbreak windows.

![Fig 8](../figures/fig08_namakkal_rolling_volatility.png)

**Fig. 9** - Additive seasonal decomposition (Namakkal): trend, seasonal and residual components.

![Fig 9](../figures/fig09_namakkal_seasonal_decomposition.png)

**Fig. 10** - Autocorrelation (ACF) and partial autocorrelation (PACF), Namakkal zone.

![Fig 10](../figures/fig10_namakkal_acf_pacf.png)
