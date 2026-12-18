# Section 2 - Data Preprocessing and Cleansing

## Cleansing steps applied

| Step                                                       |   Rows_After_Step | Detail                                                 |
|:-----------------------------------------------------------|------------------:|:-------------------------------------------------------|
| Raw rows collected                                         |              4621 |                                                        |
| 1. Removed exact duplicate rows                            |              4570 | -51 rows                                               |
| 2. Standardised Zone text                                  |              4570 | 24 spellings -> 6 zones                                |
| 3. Parsed Date (ISO, DD-MM-YYYY, DD/MM/YYYY, YYYY.MM.DD)   |              4570 | 0 rows failed to parse                                 |
| 4. Converted invalid (<= 0) prices to missing              |              4570 | 13 invalid -> NaN (172 missing in total)               |
| 5. Time-based interpolation within each zone               |              4570 | missing after imputation: 0                            |
| 6. Collapsed same Zone+Date rows by averaging              |              4566 | -4 rows                                                |
| 7. Outlier treatment (IQR per zone x outbreak cross-check) |              4566 | 179 flagged: 165 winsorised, 14 kept as genuine shocks |


## Final validation

| Validation_Check                   | Result                                                                         |
|:-----------------------------------|:-------------------------------------------------------------------------------|
| Rows x columns                     | 4,566 x 3                                                                      |
| Missing values                     | 0                                                                              |
| Duplicate Zone+Date keys           | 0                                                                              |
| Non-numeric or non-positive prices | 0                                                                              |
| Zones                              | Bengaluru, Chennai, Delhi, Hyderabad, Mumbai, Namakkal                         |
| Date range                         | 2024-08-01 -> 2026-08-31                                                       |
| Rows per zone                      | Bengaluru=761, Chennai=761, Delhi=761, Hyderabad=761, Mumbai=761, Namakkal=761 |


## Outliers kept as genuine market shocks

| Zone     | Date       |   Original_Price |   Local_Level |   Deviation |   Lower_Bound_Dev |   Upper_Bound_Dev | Decision                               |   Treated_Price |
|:---------|:-----------|-----------------:|--------------:|------------:|------------------:|------------------:|:---------------------------------------|----------------:|
| Namakkal | 2025-11-02 |           543.78 |        527.5  |       16.28 |            -13.11 |             13.16 | Kept (outbreak window - genuine shock) |          543.78 |
| Namakkal | 2025-11-03 |           543.07 |        529.17 |       13.9  |            -13.11 |             13.16 | Kept (outbreak window - genuine shock) |          543.07 |
| Namakkal | 2025-11-08 |           529.17 |        543.07 |      -13.9  |            -13.11 |             13.16 | Kept (outbreak window - genuine shock) |          529.17 |
| Chennai  | 2025-05-12 |           547.9  |        520.99 |       26.91 |            -16.65 |             16.55 | Kept (outbreak window - genuine shock) |          547.9  |
| Chennai  | 2025-05-13 |           584.61 |        522.68 |       61.93 |            -16.65 |             16.55 | Kept (outbreak window - genuine shock) |          584.61 |
| Chennai  | 2025-05-14 |           590.53 |        520.99 |       69.54 |            -16.65 |             16.55 | Kept (outbreak window - genuine shock) |          590.53 |
| Chennai  | 2025-05-15 |           585.42 |        522.99 |       62.43 |            -16.65 |             16.55 | Kept (outbreak window - genuine shock) |          585.42 |
| Chennai  | 2025-05-16 |           553.44 |        522.99 |       30.45 |            -16.65 |             16.55 | Kept (outbreak window - genuine shock) |          553.44 |
| Mumbai   | 2025-04-01 |           628.47 |        602.93 |       25.54 |            -25.01 |             24.59 | Kept (outbreak window - genuine shock) |          628.47 |
| Mumbai   | 2026-03-18 |           623.95 |        596.2  |       27.75 |            -25.01 |             24.59 | Kept (outbreak window - genuine shock) |          623.95 |
| Mumbai   | 2026-03-19 |           633.55 |        596.2  |       37.35 |            -25.01 |             24.59 | Kept (outbreak window - genuine shock) |          633.55 |
| Mumbai   | 2026-03-20 |           623.15 |        593.28 |       29.87 |            -25.01 |             24.59 | Kept (outbreak window - genuine shock) |          623.15 |
| Mumbai   | 2026-03-21 |           647.74 |        596.33 |       51.41 |            -25.01 |             24.59 | Kept (outbreak window - genuine shock) |          647.74 |
| Delhi    | 2024-12-25 |           611.75 |        594.28 |       17.47 |            -15.86 |             15.95 | Kept (outbreak window - genuine shock) |          611.75 |


## Justification of methods

- **Time-based interpolation** instead of a mean/median fill: prices within a zone are a smooth, autocorrelated series, so interpolation preserves the local trend.

- **Invalid prices become missing** so they are repaired by the same logic as real gaps instead of being kept as zeros.

- **Outliers are not blindly deleted**: IQR bounds are taken on each price's deviation from its 15-day rolling median, so the multi-year trend is not mistaken for outliers. Every flag is checked against that zone's outbreak windows; only flags outside a window are treated as entry errors and capped (winsorised) at the IQR bound.

- **Key-based duplicates are averaged** rather than keeping the first copy, so no information from either copy is discarded.
