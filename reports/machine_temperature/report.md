# Run report: machine_temperature

## Data
`machine_temperature`: 22,683 observations, 2013-12-02 21:15:00 to 2014-02-19 15:25:00, frequency `5min`, 0 missing.

## Anomaly detection
Event-level scores against 4 labelled windows (burn-in 2880 steps excluded; flags within 36 steps merged into one event).

| detector | precision | recall | f1 | windows_detected | n_events | false_events | flagged_points |
|---|---|---|---|---|---|---|---|
| isolation_forest | 1.000 | 0.667 | 0.800 | 2/3 | 2 | 0 | 1235 |
| lightgbm_residual | 0.800 | 0.667 | 0.727 | 2/3 | 5 | 1 | 683 |
| ensemble | 0.800 | 0.667 | 0.727 | 2/3 | 5 | 1 | 815 |
| rolling_zscore | 0.333 | 0.667 | 0.444 | 2/3 | 9 | 6 | 543 |
| stl_residual | 0.190 | 1.000 | 0.320 | 3/3 | 21 | 17 | 2224 |

![rolling_zscore](figures/anomalies_rolling_zscore.png)

![stl_residual](figures/anomalies_stl_residual.png)

![isolation_forest](figures/anomalies_isolation_forest.png)

![lightgbm_residual](figures/anomalies_lightgbm_residual.png)

![ensemble](figures/anomalies_ensemble.png)

## Run time

| index | seconds |
|---|---|
| data | 0.010 |
| anomaly | 86.830 |
