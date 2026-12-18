# Run report: household_power

## Data
`household_power`: 34,589 observations, 2006-12-16 17:00:00 to 2010-11-26 21:00:00, frequency `h`, 431 missing.

## Imputation benchmark
MAE when 30 random gaps of each length are hidden and reconstructed (columns = gap length in steps).

| imputer | 1 | 6 | 24 | 72 |
|---|---|---|---|---|
| ffill | 0.505 | 0.819 | 0.820 | 0.776 |
| linear | 0.322 | 0.518 | 0.751 | 0.740 |
| rolling | 0.906 | 0.698 | 0.796 | 0.751 |
| seasonal | 0.262 | 0.486 | 0.543 | 0.557 |
| stl | 0.502 | 0.478 | 0.510 | 0.686 |

## Missing data
431 missing points (1.25%) filled with `SeasonalInterpolationImputer()`.

![imputation](figures/imputation_example.png)

## Backtest leaderboard
52 walk-forward folds, horizon 24 steps, `ExpandingWindowSplitter`, refit=4. Metrics are means over folds; MASE < 1 beats a seasonal-naive forecast (one-day season).

| model | mae | rmse | smape | mase | fit_seconds |
|---|---|---|---|---|---|
| ridge | 0.432 | 0.535 | 45.910 | 0.659 | 0.552 |
| ensemble_gbm | 0.443 | 0.556 | 47.428 | 0.675 | 34.709 |
| lightgbm | 0.443 | 0.560 | 46.882 | 0.675 | 15.638 |
| xgboost | 0.447 | 0.561 | 48.223 | 0.683 | 12.811 |
| random_forest | 0.454 | 0.567 | 48.302 | 0.693 | 57.010 |
| seasonal_average_4w | 0.458 | 0.594 | 46.596 | 0.698 | 0.011 |
| arima_fourier | 0.461 | 0.599 | 47.281 | 0.704 | 12.532 |
| theta | 0.470 | 0.614 | 48.527 | 0.718 | 2.132 |
| seasonal_naive_day | 0.505 | 0.698 | 47.533 | 0.771 | 0.012 |
| seasonal_naive_week | 0.520 | 0.720 | 50.609 | 0.793 | 0.011 |
| holt_winters | 0.539 | 0.664 | 59.513 | 0.822 | 11.426 |

![leaderboard](figures/leaderboard.png)

![backtest](figures/backtest_last_week.png)

![horizon](figures/error_by_horizon.png)

## Final forecast
Model `ridge` refitted on all data; 48-step forecast saved to `forecast.csv`, model to `model.joblib`.

![forecast](figures/forecast.png)

![importance](figures/feature_importance.png)

## Run time

| index | seconds |
|---|---|
| data | 18.786 |
| backtest | 175.629 |
| final_forecast | 1.522 |
