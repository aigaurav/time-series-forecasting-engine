# Run report: synthetic

## Data
`synthetic`: 2,016 observations, 2024-01-01 00:00:00 to 2024-03-24 23:00:00, frequency `h`, 40 missing.

## Imputation benchmark
MAE when 10 random gaps of each length are hidden and reconstructed (columns = gap length in steps).

| imputer | 1 | 12 |
|---|---|---|
| ffill | 5.652 | 21.106 |
| linear | 3.155 | 9.999 |
| seasonal | 2.979 | 3.063 |

## Missing data
40 missing points (1.98%) filled with `SeasonalInterpolationImputer(seasonality='daily')`.

![imputation](figures/imputation_example.png)

## Backtest leaderboard
6 walk-forward folds, horizon 24 steps, `ExpandingWindowSplitter`, refit=True. Metrics are means over folds; MASE < 1 beats a seasonal-naive forecast (one-day season).

| model | mae | rmse | smape | mase | fit_seconds |
|---|---|---|---|---|---|
| ridge | 2.945 | 4.268 | 2.659 | 0.458 | 0.789 |
| xgboost | 3.808 | 5.234 | 3.370 | 0.592 | 0.604 |
| seasonal_naive | 6.461 | 8.115 | 5.659 | 1.006 | 0.000 |

![leaderboard](figures/leaderboard.png)

![backtest](figures/backtest_last_week.png)

![horizon](figures/error_by_horizon.png)

## Final forecast
Model `ridge` refitted on all data; 48-step forecast saved to `forecast.csv`, model to `model.joblib`.

![forecast](figures/forecast.png)

![importance](figures/feature_importance.png)

## Anomaly detection
![stl](figures/anomalies_stl.png)

![rolling_zscore](figures/anomalies_rolling_zscore.png)

## Run time

| index | seconds |
|---|---|
| data | 0.134 |
| backtest | 1.955 |
| final_forecast | 0.611 |
| anomaly | 0.426 |
