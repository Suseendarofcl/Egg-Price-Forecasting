# Section 4 - Data Integration

## Sources merged

| Source                                      | Join_Key                 |   Source_Rows |   Missing_Before |   Missing_After |
|:--------------------------------------------|:-------------------------|--------------:|-----------------:|----------------:|
| Maize / feed price (Agmarknet-style)        | Date                     |           761 |               15 |               0 |
| Diesel / fuel price (PPAC-style)            | Date                     |           761 |                8 |               0 |
| Weather - Temperature, Humidity (IMD-style) | Date + Zone              |          4566 |              120 |               0 |
| Bird-flu outbreak windows (DAHD-style)      | Date in window, per Zone |             8 |                0 |               0 |


**Integrated dataset:** 4,566 rows x 8 columns (Zone, Date, Egg_Price, Maize_Price, Diesel_Price, Temperature, Humidity, Bird_Flu).

## Subsets / views created

| Subset                                      |   Rows | Used_For                                                    |
|:--------------------------------------------|-------:|:------------------------------------------------------------|
| Zone-specific subset - Namakkal only        |    761 | single-zone volatility, decomposition, ACF/PACF (Section 5) |
| Festival-season subset - Oct-Dec, all zones |   1104 | seasonal demand behaviour vs rest of year                   |


## Integration strategy

- National sources (feed, diesel) merge on Date only - they are not zone-specific, so no row duplication is introduced.

- Zone-specific sources (weather, outbreaks) merge on the Date + Zone key so each zone keeps its own local conditions.

- Every join is a left join from the primary price series, so no price observation is lost even if a supporting source has a gap on that date (gaps are interpolated within each source first).
