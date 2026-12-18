# Time-Series Forecasting Engine

Compare forecasts under the conditions in which they would have been made. A shared Python interface runs statistical models, machine-learning regressors and ensembles through walk-forward backtests, with prediction intervals and anomaly detection.

[Quick start](#quick-start) · [Results](#results) · [Adding a new model](#adding-a-new-model)

*Object-Oriented Programming project · Gaurav Waghmare · May – June 2025*

## Results

Three real datasets, each run end to end by one YAML config (`make experiments`). Every number below is from a **walk-forward backtest**: models only ever see data before each forecast origin. Full tables are in [reports/RESULTS.md](reports/RESULTS.md); each run also writes a `report.md` with figures.

### 1 · Forecasting: NYC taxi demand (30-min, day-ahead)

60 daily forecast origins (3 Dec 2014 – 31 Jan 2015, including Christmas, New Year and a blizzard), each forecasting the next 48 half-hours. Models refit weekly and receive new data through `update()` in between. MASE < 1 means the model beats a same-time-yesterday forecast.

| Model | MAE (passengers) | RMSE | sMAPE % | MASE |
|---|---|---|---|---|
| **Random Forest** | **1,877** | **2,449** | **16.0** | **0.746** |
| Ensemble (XGB + LGBM + RF) | 1,956 | 2,481 | 17.0 | 0.775 |
| XGBoost | 2,065 | 2,618 | 18.2 | 0.817 |
| LightGBM | 2,103 | 2,622 | 19.1 | 0.832 |
| Seasonal average (4 weeks) | 2,346 | 2,893 | 19.7 | 0.930 |
| Theta | 2,364 | 2,956 | 19.5 | 0.935 |
| Seasonal naive (last week) | 2,477 | 3,074 | 20.4 | 0.986 |
| ARIMA + Fourier terms | 2,962 | 3,731 | 26.3 | 1.177 |
| Holt-Winters | 2,986 | 3,472 | 35.8 | 1.183 |
| Naive (last value) | 6,920 | 8,249 | 54.0 | 2.749 |

The tree models win: **Random Forest has 24% lower MAE than the best simple baseline** (same slot last week). Ridge, a log-target XGBoost and Holt-Winters were also tested; see the full table.

![leaderboard](reports/nyc_taxi/figures/leaderboard.png)
![backtest](reports/nyc_taxi/figures/backtest_last_week.png)

The final model is refit on all data and wrapped in `ConformalForecaster` for **90% prediction intervals**. These are wide here because the calibration window contains the January blizzard, which is the honest uncertainty for this period.

![forecast](reports/nyc_taxi/figures/forecast.png)

### 2 · Imputation + forecasting: household power (hourly, real sensor outages)

The UCI meter has **431 missing hours in 12 real outages (up to 5 days)**. Imputers were scored by hiding 30 random runs of *known* values at each gap length:

| Imputer, MAE (kW) | 1 h | 6 h | 24 h | 72 h |
|---|---|---|---|---|
| Forward fill | 0.505 | 0.819 | 0.820 | 0.776 |
| Linear interpolation | 0.322 | 0.518 | 0.751 | 0.740 |
| Rolling median | 0.906 | 0.698 | 0.796 | 0.751 |
| STL decomposition | 0.502 | **0.478** | **0.510** | 0.686 |
| **Seasonal (weekly profile × local level)** | **0.262** | 0.486 | 0.543 | **0.557** |

On the taxi series the seasonal imputer's advantage is larger: MAE 962 vs 5,697 for linear interpolation on 12-hour gaps.

![imputation](reports/household_power/figures/imputation_example.png)

Day-ahead forecasts (24 h) were then made from 52 weekly origins across the final year:

| Model | MAE (kW) | RMSE | MASE |
|---|---|---|---|
| **Ridge (lags + calendar)** | **0.432** | **0.535** | **0.659** |
| LightGBM | 0.443 | 0.560 | 0.675 |
| Ensemble (XGB + LGBM) | 0.443 | 0.556 | 0.675 |
| XGBoost | 0.447 | 0.561 | 0.683 |
| Seasonal average (4 weeks) | 0.458 | 0.594 | 0.698 |
| Seasonal naive (yesterday) | 0.505 | 0.698 | 0.771 |

A single household's load is dominated by unpredictable appliance switching. Every model is only **6% better than the 4-week seasonal average**, and a regularised linear model is as good as boosted trees. Both of these are useful findings for this kind of data.

### 3 · Anomaly detection against labelled incidents (Numenta Anomaly Benchmark)

Scored at event level (a labelled window counts as found if any detection overlaps it; precision = detected events that hit a window). **Thresholds were chosen on NYC taxi and applied unchanged to machine temperature**, so only the machine-temperature column is an out-of-sample result.

| Detector | Taxi F1 (tuning set) | Taxi windows found | Machine temp. F1 (held out) | Machine windows found |
|---|---|---|---|---|
| Isolation Forest (window features) | 1.00 | 5/5, 0 false | **0.80** | 2/3, 0 false |
| Ensemble (IForest + LightGBM residual) | 0.82 | 5/5, 4 false | 0.73 | 2/3, 1 false |
| LightGBM forecast residual | 0.79 | 5/5, 6 false | 0.73 | 2/3, 1 false |
| Rolling robust z-score | 0.33 | 4/5 | 0.44 | 2/3 |
| STL residual | 0.31 | 5/5, 80 false | 0.32 | 3/3, 17 false |

The taxi incidents found are the NYC Marathon, Thanksgiving, Christmas, New Year and the January 2015 blizzard. Several of the "false" events land on days with plausible real causes that NAB does not label, for example Labor Day on 1 Sep 2014.

![anomalies](reports/nyc_taxi/figures/anomalies_ensemble.png)

### Engineering

* **87 tests, 94% line coverage**: contract tests run over every registered model, imputer and detector; there are also leakage tests, refit-policy tests and an end-to-end pipeline + CLI test.
* Full taxi run (13 models × 60 folds + anomalies): about 5 minutes on an 8 GB M2 laptop. Household power run: about 3 minutes.


## What's inside

| Area | Classes | Notes |
|---|---|---|
| **Core contract** | `BaseEstimator`, `BaseForecaster`, `BaseTransformer` | `get_params`/`set_params`/`clone`; template methods `fit → _fit`, `predict → _predict`, `update → _update`; save/load |
| **Models** (15, registered by name) | `NaiveForecaster`, `SeasonalNaiveForecaster`, `SeasonalAverageForecaster`, `MovingAverageForecaster`, `DriftForecaster`, `HoltWintersForecaster`, `ThetaForecaster`, `ARIMAForecaster`, `XGBoostForecaster`, `LightGBMForecaster`, `RandomForestForecaster`, `RidgeForecaster`, `SklearnForecaster`, `EnsembleForecaster`, `ConformalForecaster` | Every ML model inherits all time-series logic from `MLForecaster` and implements only `_build_regressor()` |
| **Imputation** | `BaseImputer` → `ForwardFill`, `LinearInterpolation`, `RollingStat`, `SeasonalInterpolation`, `STLImputer`; `ImputationBenchmark` | Observed values are never modified; edge gaps always fall back safely; the benchmark scores imputers by hiding known values |
| **Rolling windows** | `BaseWindowSplitter` → `ExpandingWindowSplitter`, `SlidingWindowSplitter`; `SupervisedWindowGenerator` | Leakage-free train/test folds for backtesting; lag-window `(X, Y)` matrices for window models and detectors |
| **Features** | `LagFeatures`, `RollingFeatures`, `CalendarFeatures`, `FourierFeatures`, `HolidayFeatures`, `FeaturePipeline` | Each declares its `lookback`; none can see the value being predicted (unit-tested) |
| **Backtesting** | `Backtester`, `BacktestResult`, `ModelBenchmark` | Refit every fold, never (`update` only), or every *k* folds; metrics by fold and by horizon step; ranked leaderboard |
| **Metrics** | `MAE`, `RMSE`, `MAPE`, `SMAPE`, `MASE`, `Bias`, `R2` (+ coverage, pinball) | Polymorphic `BaseMetric` objects, registered by name |
| **Anomaly detection** | `BaseAnomalyDetector` → `RollingZScore`, `STLResidual`, `IsolationForest`, `ForecastResidual` (wraps *any* forecaster), `EnsembleAnomalyDetector`; `AnomalyEvaluator` | All scores share one robust-z scale; event-level precision/recall/F1 against labelled windows |
| **Orchestration** | `PipelineConfig` (YAML), `ForecastingPipeline`, Typer CLI, Streamlit dashboard | Every component is buildable by name from YAML, including nested ensembles |

Design patterns (template method, strategy, registry/factory, composite, decorator, adapter, dependency injection, prototype) and a class diagram are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quick start

```bash
make install          # venv + dependencies + editable install
```

```bash
make synthetic        # ~10 s end-to-end run on generated data (no download)
```

```bash
make experiments      # the three real-data runs below + reports/RESULTS.md
```

```bash
make test             # unit + contract tests with coverage
```

```bash
make dashboard        # interactive Streamlit app on http://localhost:8501
```

### Python API

```python
from tsengine.data import load_dataset
from tsengine.models import XGBoostForecaster, SeasonalNaiveForecaster, ConformalForecaster
from tsengine.preprocessing import ExpandingWindowSplitter, SeasonalInterpolationImputer
from tsengine.backtesting import ModelBenchmark
from tsengine.anomaly import ForecastResidualDetector

y = load_dataset("household_power")                         # hourly, has real gaps
y = SeasonalInterpolationImputer("weekly").fit_transform(y)

splitter = ExpandingWindowSplitter(initial_train_size=25_000, horizon=24, step=168, n_folds=20)
board = ModelBenchmark(
    {"snaive": SeasonalNaiveForecaster(168), "xgb": XGBoostForecaster()}, splitter, refit=4
).run(y)

model = ConformalForecaster(XGBoostForecaster(), horizon=24, coverage=0.9).fit(y)
model.predict_interval(24)                                  # y_pred, lower, upper

detector = ForecastResidualDetector(XGBoostForecaster(), horizon=24, threshold=4, smoothing=6)
detector.fit_detect(y).events()
```

A longer tour is in [examples/quickstart.py](examples/quickstart.py).

### CLI

```bash
tsengine models                                   # list registered forecasters
```

```bash
tsengine backtest --dataset nyc_taxi --model seasonal_naive --model lightgbm --model xgboost --horizon 48 --folds 14
```

```bash
tsengine forecast --dataset household_power --model lightgbm --horizon 48 --coverage 0.9 --plot forecast.png
```

```bash
tsengine detect --dataset nyc_taxi --detector isolation_forest --threshold 4 --smoothing 12
```

```bash
tsengine run configs/nyc_taxi.yaml               # full pipeline → reports/nyc_taxi/report.md
```

### YAML config

```yaml
name: nyc_taxi
dataset: {name: nyc_taxi}
imputer: {name: seasonal, params: {seasonality: weekly}}
backtest:
  splitter: expanding
  params: {initial_train_size: 7392, horizon: 48, step: 48, n_folds: 60}
  refit: 7
models:
  seasonal_naive_week: {name: seasonal_naive, params: {season_length: 336}}
  xgboost: {name: xgboost, params: {model_params: {max_depth: 6}}}
  ensemble_gbm:
    name: ensemble
    params: {forecasters: [{name: xgboost}, {name: lightgbm}, {name: random_forest}]}
anomaly:
  detectors:
    lightgbm_residual:
      name: forecast_residual
      params: {forecaster: {name: lightgbm}, horizon: 48, threshold: 4, smoothing: 12}
```

## Adding a new model

```python
from tsengine.models import MODELS, MLForecaster

@MODELS.register("catboost")
class CatBoostForecaster(MLForecaster):
    default_model_params = {"iterations": 500, "verbose": 0}

    def _build_regressor(self):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**self._params())
```

That's all. Feature engineering, recursive or direct multi-step forecasting, backtesting, ensembles, conformal intervals, residual anomaly detection, YAML, the CLI and the contract tests all work for the new model straight away.

## Project layout

```
tsengine/
  base.py                 BaseEstimator / BaseTransformer (params, clone, fitted state)
  data/                   dataset loaders + registry (NAB, UCI, CSV, synthetic)
  preprocessing/
    imputation.py         BaseImputer + 5 strategies + ImputationBenchmark
    windows.py            window splitters + SupervisedWindowGenerator
  features/               lag / rolling / calendar / Fourier / holiday features
  models/
    base.py               BaseForecaster (template methods) + MODELS registry
    baselines.py          naive, seasonal naive, seasonal average, drift, moving average
    statistical.py        Holt-Winters, Theta, ARIMA + Fourier terms
    ml.py                 MLForecaster → XGBoost, LightGBM, RandomForest, Ridge, sklearn adapter
    ensemble.py           EnsembleForecaster, ConformalForecaster
  backtesting/            Backtester, BacktestResult, ModelBenchmark
  anomaly/                detectors + event-level evaluator
  metrics.py              BaseMetric + MAE/RMSE/MAPE/sMAPE/MASE/Bias/R²
  config.py, pipeline.py  YAML config → end-to-end pipeline → report.md
  reporting/              matplotlib figures + markdown tables
  cli.py                  `tsengine` command
app/dashboard.py          Streamlit dashboard
configs/                  experiment configs (taxi, household power, machine temp, synthetic)
reports/                  generated reports, tables and figures
tests/                    unit + contract tests (every registered model/imputer/detector)
```

## Engineering notes

* **Tested:** contract tests run over every class in each registry, so a new model, imputer or detector is tested automatically. Coverage is in the results section above. GitHub Actions runs lint, tests and a smoke pipeline on Python 3.12 and 3.13.
* **Reproducible:** pinned `requirements.txt`, fixed seeds, configs under version control, plus a `Dockerfile`: `docker build -t tsengine . && docker run -p 8501:8501 tsengine`.
* **Memory-friendly:** models default to 4 threads; `max_train_size` caps refits on long series; the backtester holds only forecasts, never fitted models.
* **Developed with** Python 3.13, pandas 3.1, scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7, statsmodels 0.15.

## Data sources

* **NYC taxi** and **machine temperature**: [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (AGPL-3.0 data repository), including its labelled anomaly windows.
* **Household power**: [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235) (CC BY 4.0), resampled to hourly by the loader. An hour counts as missing when fewer than half of its minutes were recorded.

## License

MIT
