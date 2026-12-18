"""Five-minute tour of the engine's object-oriented API.

Run:  python examples/quickstart.py
"""

from __future__ import annotations

import warnings

from tsengine.anomaly import AnomalyEvaluator, IsolationForestDetector
from tsengine.backtesting import ModelBenchmark
from tsengine.data import get_loader
from tsengine.models import (
    BaseForecaster,
    ConformalForecaster,
    EnsembleForecaster,
    LightGBMForecaster,
    SeasonalNaiveForecaster,
    XGBoostForecaster,
)
from tsengine.preprocessing import ExpandingWindowSplitter, SeasonalInterpolationImputer

warnings.filterwarnings("ignore")

# 1. Load + impute ---------------------------------------------------------------
loader = get_loader("nyc_taxi")
y = loader.load()  # downloads on first use
y = SeasonalInterpolationImputer("weekly").fit_transform(y)  # no-op here: taxi has no gaps
print(f"{len(y):,} half-hourly observations, {y.index[0]} -> {y.index[-1]}")

# 2. Polymorphism: every model is a BaseForecaster with fit / predict / update -----
models: dict[str, BaseForecaster] = {
    "seasonal_naive_week": SeasonalNaiveForecaster(season_length=336),
    "xgboost": XGBoostForecaster(),
    "lightgbm": LightGBMForecaster(),
    "ensemble": EnsembleForecaster([XGBoostForecaster(), LightGBMForecaster()]),
}

# 3. Rolling-window backtest: 14 day-ahead forecasts over the final two weeks -------
splitter = ExpandingWindowSplitter(initial_train_size=len(y) - 48 * 14, horizon=48, step=48)
board = ModelBenchmark(models, splitter, refit=7, rank_by="mase").run(y)
print("\nBacktest leaderboard\n", board.round(3).to_string())

# 4. Conformal prediction intervals around any model --------------------------------
model = ConformalForecaster(LightGBMForecaster(), horizon=48, coverage=0.9).fit(y)
print("\nNext 6 steps with 90% intervals\n", model.predict_interval(48).head(6).round(0))

# 5. Anomaly detection scored against the NAB labels --------------------------------
result = IsolationForestDetector(window=48, threshold=3, smoothing=12).fit_detect(y)
print("\nDetected events\n", result.events(max_gap=6).head(10).to_string())
print(AnomalyEvaluator(loader.labels(), max_gap=6).evaluate(result, start=y.index[672]))
