# Run report: nyc_taxi

## Data
`nyc_taxi`: 10,320 observations, 2014-07-01 00:00:00 to 2015-01-31 23:30:00, frequency `30min`, 0 missing.

## Imputation benchmark
MAE when 30 random gaps of each length are hidden and reconstructed (columns = gap length in steps).

| imputer | 1 | 6 | 24 | 48 |
|---|---|---|---|---|
| ffill | 1080.300 | 3820.044 | 8711.250 | 8271.076 |
| linear | 354.683 | 1676.987 | 5696.948 | 7871.276 |
| rolling | 2317.167 | 5441.806 | 7124.509 | 8712.842 |
| seasonal | 345.235 | 590.191 | 962.007 | 1463.196 |
| stl | 1863.472 | 3254.909 | 2883.420 | 2869.143 |

## Backtest leaderboard
60 walk-forward folds, horizon 48 steps, `ExpandingWindowSplitter`, refit=7. Metrics are means over folds; MASE < 1 beats a seasonal-naive forecast (one-day season).

| model | mae | rmse | smape | mase | fit_seconds |
|---|---|---|---|---|---|
| random_forest | 1877.201 | 2449.083 | 16.049 | 0.746 | 17.854 |
| ensemble_gbm | 1956.136 | 2481.411 | 16.977 | 0.775 | 35.750 |
| xgboost | 2064.892 | 2618.266 | 18.169 | 0.817 | 6.888 |
| lightgbm | 2103.260 | 2622.424 | 19.062 | 0.832 | 10.470 |
| seasonal_average_4w | 2345.745 | 2893.320 | 19.718 | 0.930 | 0.012 |
| theta | 2364.148 | 2955.841 | 19.535 | 0.935 | 4.507 |
| xgboost_log | 2476.642 | 3161.171 | 22.771 | 0.974 | 6.081 |
| seasonal_naive_week | 2477.280 | 3073.636 | 20.354 | 0.986 | 0.012 |
| ridge | 2869.774 | 3424.556 | 24.177 | 1.139 | 0.383 |
| arima_fourier | 2962.445 | 3730.721 | 26.327 | 1.177 | 3.764 |
| holt_winters | 2986.018 | 3472.313 | 35.821 | 1.183 | 24.285 |
| seasonal_naive_day | 3113.041 | 4066.198 | 28.222 | 1.235 | 0.013 |
| naive | 6920.425 | 8249.399 | 54.018 | 2.749 | 0.014 |

![leaderboard](figures/leaderboard.png)

![backtest](figures/backtest_last_week.png)

![horizon](figures/error_by_horizon.png)

## Final forecast
Model `random_forest` refitted on all data; 96-step forecast saved to `forecast.csv`, model to `model.joblib`.

![forecast](figures/forecast.png)

![importance](figures/feature_importance.png)

## Anomaly detection
Event-level scores against 5 labelled windows (burn-in 672 steps excluded; flags within 6 steps merged into one event).

| detector | precision | recall | f1 | windows_detected | n_events | false_events | flagged_points |
|---|---|---|---|---|---|---|---|
| isolation_forest | 1.000 | 1.000 | 1.000 | 5/5 | 5 | 0 | 221 |
| ensemble | 0.692 | 1.000 | 0.818 | 5/5 | 13 | 4 | 338 |
| lightgbm_residual | 0.647 | 1.000 | 0.786 | 5/5 | 17 | 6 | 338 |
| rolling_zscore | 0.208 | 0.800 | 0.331 | 4/5 | 24 | 19 | 151 |
| stl_residual | 0.184 | 1.000 | 0.310 | 5/5 | 98 | 80 | 2015 |

![rolling_zscore](figures/anomalies_rolling_zscore.png)

![stl_residual](figures/anomalies_stl_residual.png)

![isolation_forest](figures/anomalies_isolation_forest.png)

![lightgbm_residual](figures/anomalies_lightgbm_residual.png)

![ensemble](figures/anomalies_ensemble.png)

## Run time

| index | seconds |
|---|---|
| data | 13.641 |
| backtest | 221.533 |
| final_forecast | 32.927 |
| anomaly | 47.902 |
