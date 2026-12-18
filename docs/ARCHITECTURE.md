# Architecture

`tsengine` is organised around **small abstract base classes with one job each**. Every
concrete component is a subclass that overrides one or two protected hooks; the
orchestration code (backtester, detectors, pipeline, CLI, dashboard) only ever calls the
public, polymorphic methods of the base classes.

## Class hierarchy

```mermaid
classDiagram
    direction LR
    class BaseEstimator {
        <<abstract>>
        +get_params()
        +set_params(**p)
        +clone()
        +is_fitted
    }
    class BaseTransformer {
        <<abstract>>
        +fit(y)
        +transform(y)*
        +fit_transform(y)
    }
    class BaseImputer {
        <<abstract>>
        +transform(y)  template
        #_impute(y)*
    }
    class BaseForecaster {
        <<abstract>>
        +fit(y)  template
        +predict(horizon)  template
        +update(y_new)
        +save() / load()
        #_fit(y)*
        #_predict(h, index)*
        #_update(y_new)
    }
    class MLForecaster {
        <<abstract>>
        lags, rolling, calendar, fourier
        recursive | direct strategy
        #_build_regressor()*
    }
    class BaseWindowSplitter {
        <<abstract>>
        +split(y)* Iterator~WindowSplit~
    }
    class BaseFeature {
        <<abstract>>
        +transform(y)* DataFrame
        +lookback
    }
    class BaseAnomalyDetector {
        <<abstract>>
        +fit(y) / score(y) / detect(y)  template
        #_raw_scores(y)*
    }
    class BaseMetric {
        <<abstract>>
        +__call__(y_true, y_pred)
        #_compute()*
    }
    class BaseDataLoader {
        <<abstract>>
        +load()  template
        +labels()
        #_load()*
    }

    BaseEstimator <|-- BaseTransformer
    BaseTransformer <|-- BaseImputer
    BaseImputer <|-- ForwardFill
    BaseImputer <|-- Linear
    BaseImputer <|-- RollingStat
    BaseImputer <|-- SeasonalInterpolation
    BaseImputer <|-- STLImputer
    BaseEstimator <|-- BaseForecaster
    BaseForecaster <|-- Naive
    BaseForecaster <|-- SeasonalNaive
    BaseForecaster <|-- SeasonalAverage
    BaseForecaster <|-- MovingAverage
    BaseForecaster <|-- Drift
    BaseForecaster <|-- HoltWinters
    BaseForecaster <|-- Theta
    BaseForecaster <|-- ARIMA
    BaseForecaster <|-- MLForecaster
    MLForecaster <|-- XGBoost
    MLForecaster <|-- LightGBM
    MLForecaster <|-- RandomForest
    MLForecaster <|-- Ridge
    MLForecaster <|-- SklearnAdapter
    BaseForecaster <|-- EnsembleForecaster
    BaseForecaster <|-- ConformalForecaster
    EnsembleForecaster o-- BaseForecaster : members
    ConformalForecaster o-- BaseForecaster : wraps
    BaseEstimator <|-- BaseWindowSplitter
    BaseWindowSplitter <|-- ExpandingWindowSplitter
    BaseWindowSplitter <|-- SlidingWindowSplitter
    BaseEstimator <|-- BaseFeature
    BaseFeature <|-- Lag
    BaseFeature <|-- Rolling
    BaseFeature <|-- Calendar
    BaseFeature <|-- Fourier
    BaseFeature <|-- Holiday
    MLForecaster o-- FeaturePipeline
    FeaturePipeline o-- BaseFeature
    BaseEstimator <|-- BaseAnomalyDetector
    BaseAnomalyDetector <|-- RollingZScore
    BaseAnomalyDetector <|-- STLResidual
    BaseAnomalyDetector <|-- IsolationForest
    BaseAnomalyDetector <|-- ForecastResidual
    BaseAnomalyDetector <|-- EnsembleDetector
    ForecastResidual o-- BaseForecaster : any model
    BaseEstimator <|-- BaseDataLoader
```

## Design patterns and where they live

| Pattern | Where | Why |
|---|---|---|
| **Template method** | `BaseForecaster.fit/predict/update`, `BaseImputer.transform`, `BaseAnomalyDetector.detect`, `BaseDataLoader.load` | Validation, frequency handling, index construction, normalisation and bookkeeping are written once; subclasses implement only `_fit`, `_predict`, `_impute`, `_raw_scores`, `_load`. |
| **Strategy** | Imputers, window splitters, metrics, `MLForecaster.strategy` (recursive / direct) | Interchangeable algorithms behind one interface, picked at run time from YAML. |
| **Registry + factory** | `utils.Registry`, `@MODELS.register("xgboost")`, `config.build_component` | New classes become available to configs, CLI and dashboard by adding one decorator. |
| **Composite** | `EnsembleForecaster`, `FeaturePipeline`, `EnsembleAnomalyDetector` | A group of components is itself a component - an ensemble can be backtested, saved or wrapped like a single model. |
| **Decorator / wrapper** | `ConformalForecaster` | Adds prediction intervals to *any* forecaster without touching it. |
| **Adapter** | `SklearnForecaster`, the `MLForecaster` subclasses | Wrap third-party regressors (XGBoost, LightGBM, scikit-learn) into the forecasting protocol. |
| **Dependency injection** | `Backtester(forecaster, splitter)`, `ForecastResidualDetector(forecaster)` | The backtest loop and the residual detector are generic over the model they receive. |
| **Prototype** | `BaseEstimator.clone()` | The backtester clones the prototype model for every refit, so folds never share state. |

## Data flow of one pipeline run

```mermaid
flowchart LR
    A[BaseDataLoader.load] --> B[ImputationBenchmark<br/>optional]
    A --> C[BaseImputer.fit_transform]
    C --> D[ModelBenchmark]
    D -->|for each model| E[Backtester]
    E -->|for each fold| F["splitter.split -> clone().fit / update -> predict"]
    F --> G[BacktestResult<br/>metrics by fold & step]
    G --> H[Leaderboard + plots]
    C --> I[ConformalForecaster<br/>best model, full data]
    I --> J[forecast.csv + model.joblib]
    C --> K[BaseAnomalyDetector.fit_detect]
    K --> L[AnomalyEvaluator<br/>vs labelled windows]
    H & J & L --> M[report.md]
```

## Leakage guarantees

* Features at time *t* only use observations strictly before *t* (`LagFeatures`
  requires lags >= 1, `RollingFeatures` requires `shift >= 1`). A unit test overwrites
  `y_t` and asserts that the feature row at *t* is unchanged.
* Splitters only produce folds whose test window starts right after the training
  window; `Backtester` asserts nothing and needs nothing more, because the model only
  ever receives `y.iloc[train]` (plus, without refit, the newly observed points via
  `update`).
* Imputers fitted inside `ImputationBenchmark` see only the masked series.
* `ConformalForecaster` calibrates on a walk-forward backtest *inside* its training data.

## Adding a model

```python
from tsengine.models import MODELS, MLForecaster

@MODELS.register("catboost")
class CatBoostForecaster(MLForecaster):
    default_model_params = {"iterations": 500, "verbose": 0}

    def _build_regressor(self):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**self._params())
```

It is now usable from Python, from YAML (`{name: catboost}`), from the CLI
(`tsengine backtest --model catboost`), inside ensembles, inside
`ConformalForecaster` and inside `ForecastResidualDetector`, and the contract tests in
`tests/test_models.py` pick it up automatically because they iterate over the registry.
