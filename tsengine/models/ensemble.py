"""Model composition: ensembles and conformal prediction intervals.

Both classes are themselves :class:`BaseForecaster` objects that *contain* other
forecasters (composite / decorator patterns), so they can be backtested, saved, wrapped
again or used inside an anomaly detector exactly like a single model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tsengine.models.base import MODELS, BaseForecaster


@MODELS.register("ensemble")
class EnsembleForecaster(BaseForecaster):
    """Weighted mean (or median) of several forecasters."""

    def __init__(
        self,
        forecasters: Sequence[BaseForecaster],
        weights: Sequence[float] | None = None,
        aggregation: str = "mean",
    ) -> None:
        self.forecasters = forecasters
        self.weights = weights
        self.aggregation = aggregation

    def _fit(self, y: pd.Series) -> None:
        if not self.forecasters:
            raise ValueError("EnsembleForecaster needs at least one member.")
        if self.aggregation not in {"mean", "median"}:
            raise ValueError("aggregation must be 'mean' or 'median'.")
        if self.weights is not None and len(self.weights) != len(self.forecasters):
            raise ValueError("weights and forecasters must have the same length.")
        self.forecasters_ = [f.clone().fit(y) for f in self.forecasters]

    def _update(self, y_new: pd.Series) -> None:
        for f in self.forecasters_:
            f.update(y_new)

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        preds = np.vstack([f.predict(horizon).to_numpy() for f in self.forecasters_])
        if self.aggregation == "median":
            return np.median(preds, axis=0)
        w = np.ones(len(preds)) if self.weights is None else np.asarray(self.weights, float)
        return (w[:, None] * preds).sum(axis=0) / w.sum()

    def predict_members(self, horizon: int) -> pd.DataFrame:
        self.check_is_fitted()
        return pd.concat([f.predict(horizon) for f in self.forecasters_], axis=1)

    @property
    def name(self) -> str:
        return "Ensemble(" + "+".join(f.name for f in self.forecasters) + ")"


@MODELS.register("conformal")
class ConformalForecaster(BaseForecaster):
    """Adds distribution-free prediction intervals to *any* forecaster.

    During ``fit`` the wrapped model is backtested on the tail of the training data; the
    absolute errors observed at each horizon step form the calibration set. The interval
    half-width for step *h* is the finite-sample-corrected ``coverage`` quantile of those
    errors (split conformal prediction, one quantile per step because uncertainty grows
    with the horizon).

    ``nonnegative`` clips forecasts and lower bounds at zero; ``None`` (default) enables it
    automatically when the training series never goes below zero (counts, demand, power).
    """

    supports_intervals = True

    def __init__(
        self,
        forecaster: BaseForecaster,
        horizon: int,
        coverage: float = 0.9,
        n_calibration_folds: int = 20,
        step: int | None = None,
        nonnegative: bool | None = None,
    ) -> None:
        self.forecaster = forecaster
        self.horizon = horizon
        self.coverage = coverage
        self.n_calibration_folds = n_calibration_folds
        self.step = step
        self.nonnegative = nonnegative

    def _fit(self, y: pd.Series) -> None:
        from tsengine.backtesting import Backtester
        from tsengine.preprocessing.windows import ExpandingWindowSplitter

        step = self.step or self.horizon
        initial = len(y) - self.horizon - step * (self.n_calibration_folds - 1)
        if initial < max(self.horizon, 10):
            raise ValueError("Not enough data to calibrate the requested number of folds.")
        splitter = ExpandingWindowSplitter(initial, self.horizon, step=step)
        result = Backtester(self.forecaster, splitter, refit=False).run(y)
        errors = result.forecasts.assign(abs_err=lambda d: (d.y_true - d.y_pred).abs())
        self.calibration_errors_ = errors.pivot(index="fold", columns="step", values="abs_err")
        self.model_ = self.forecaster.clone().fit(y)
        self.clip_ = bool((y >= 0).all()) if self.nonnegative is None else self.nonnegative

    def _quantiles(self, coverage: float) -> np.ndarray:
        errs = self.calibration_errors_.to_numpy()
        n = errs.shape[0]
        level = min(1.0, np.ceil((n + 1) * coverage) / n)
        return np.quantile(errs, level, axis=0, method="higher")

    def _update(self, y_new: pd.Series) -> None:
        self.model_.update(y_new)

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        pred = self.model_.predict(horizon).to_numpy()
        return np.maximum(pred, 0) if self.clip_ else pred

    def predict_interval(self, horizon: int, coverage: float | None = None) -> pd.DataFrame:
        coverage = self.coverage if coverage is None else coverage
        if horizon > self.horizon:
            raise ValueError(f"Intervals were calibrated for up to {self.horizon} steps.")
        forecast = self.predict(horizon)
        point = forecast.to_numpy()
        q = self._quantiles(coverage)[:horizon]
        lower = np.maximum(point - q, 0) if self.clip_ else point - q
        return pd.DataFrame(
            {"y_pred": point, "lower": lower, "upper": point + q}, index=forecast.index
        )

    @property
    def name(self) -> str:
        return f"Conformal({self.forecaster.name})"
