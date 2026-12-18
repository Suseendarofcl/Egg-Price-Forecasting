# Section 1 - Data Quality Assessment

Audit of `data/raw/raw_egg_price.csv` before any cleaning.

## Issues identified

| Issue                                                     | Count                                | % of Raw Rows   |
|:----------------------------------------------------------|:-------------------------------------|:----------------|
| Total raw rows collected                                  | 4621                                 | 100%            |
| Missing Egg_Price values                                  | 159                                  | 3.44%           |
| Exact duplicate rows                                      | 51                                   | 1.10%           |
| Invalid entries (price <= 0)                              | 13                                   | 0.28%           |
| Inconsistent Zone-name spellings                          | 24 distinct strings for 6 real zones | -               |
| Non-standard date formats                                 | 45                                   | 0.97%           |
| Statistical outliers flagged (IQR, per zone)              | 174                                  | 3.77%           |
| Near-duplicate Zone+Date keys (surface after exact dedup) | 4                                    | 0.09%           |


## Zone-name spellings found

| Canonical_Zone   | Raw_Spelling   |   Rows |
|:-----------------|:---------------|-------:|
| Bengaluru        | ' BENGALURU '  |     20 |
| Bengaluru        | 'Bengaluru'    |    709 |
| Bengaluru        | 'Bengaluru '   |     20 |
| Bengaluru        | 'bengaluru'    |     20 |
| Chennai          | ' CHENNAI '    |     21 |
| Chennai          | 'Chennai'      |    711 |
| Chennai          | 'Chennai '     |     20 |
| Chennai          | 'chennai'      |     20 |
| Delhi            | ' DELHI '      |     20 |
| Delhi            | 'Delhi'        |    714 |
| Delhi            | 'Delhi '       |     20 |
| Delhi            | 'delhi'        |     20 |
| Hyderabad        | ' HYDERABAD '  |     20 |
| Hyderabad        | 'Hyderabad'    |    709 |
| Hyderabad        | 'Hyderabad '   |     20 |
| Hyderabad        | 'hyderabad'    |     21 |
| Mumbai           | ' MUMBAI '     |     20 |
| Mumbai           | 'Mumbai'       |    705 |
| Mumbai           | 'Mumbai '      |     20 |
| Mumbai           | 'mumbai'       |     20 |
| Namakkal         | ' NAMAKKAL '   |     20 |
| Namakkal         | 'Namakkal'     |    710 |
| Namakkal         | 'Namakkal '    |     21 |
| Namakkal         | 'namakkal'     |     20 |


## Date formats found

| Date_Format      |   Rows |
|:-----------------|-------:|
| YYYY-MM-DD (ISO) |   4576 |
| YYYY.MM.DD       |     15 |
| DD/MM/YYYY       |     15 |
| DD-MM-YYYY       |     15 |


## IQR outliers per zone (raw, valid prices; bounds on deviation from the 15-day rolling median)

| Zone      |   Lower_Bound_Deviation |   Upper_Bound_Deviation |   Outliers_Flagged |
|:----------|------------------------:|------------------------:|-------------------:|
| Bengaluru |                  -10.44 |                   10.39 |                 34 |
| Chennai   |                  -17.49 |                   17.37 |                 26 |
| Delhi     |                  -16.4  |                   16.32 |                 23 |
| Hyderabad |                  -16.16 |                   16.35 |                 35 |
| Mumbai    |                  -25.87 |                   25.49 |                 28 |
| Namakkal  |                  -13.54 |                   13.39 |                 28 |


## Missing values by zone and year

| Zone      |   2024 |   2025 |   2026 |
|:----------|-------:|-------:|-------:|
| Bengaluru |      6 |     17 |      8 |
| Chennai   |      0 |     15 |      9 |
| Delhi     |      5 |     18 |     12 |
| Hyderabad |      4 |     12 |      6 |
| Mumbai    |      5 |     12 |     11 |
| Namakkal  |      5 |      9 |      5 |


## Documentation of issues

- Missing values are spread across zones and years (table above), consistent with intermittent reporting gaps rather than one lost block.

- Duplicates are both exact repeated rows and near-duplicates that share a Zone+Date key but carry a missing price; the latter only surface after the exact pass.

- Invalid entries are zero or negative prices - impossible for a per-100-egg price, treated as data-entry errors.

- Zone spellings differ by casing and leading/trailing whitespace.

- A minority of dates use DD-MM-YYYY, DD/MM/YYYY or YYYY.MM.DD.

- IQR outliers are NOT treated here: Section 2 cross-checks each one against the outbreak windows before deciding whether it is an error or a genuine shock.
