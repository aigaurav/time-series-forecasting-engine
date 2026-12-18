"""Forecast accuracy metrics as small polymorphic objects (callable, named, registered)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from tsengine.utils.registry import Registry

METRICS: Registry[BaseMetric] = Registry("metric")


class BaseMetric(ABC):
    name: str = "metric"
    greater_is_better: bool = False

    def __call__(self, y_true, y_pred, *, y_train=None) -> float:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}.")
        if y_true.size == 0:
            return float("nan")
        return float(self._compute(y_true, y_pred, y_train))

    @abstractmethod
    def _compute(self, y_true: np.ndarray, y_pred: np.ndarray, y_train) -> float: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


@METRICS.register("mae")
class MAE(BaseMetric):
    name = "mae"

    def _compute(self, y_true, y_pred, y_train):
        return np.mean(np.abs(y_true - y_pred))


@METRICS.register("rmse")
class RMSE(BaseMetric):
    name = "rmse"

    def _compute(self, y_true, y_pred, y_train):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))


@METRICS.register("mape")
class MAPE(BaseMetric):
    """Mean absolute percentage error (in %), ignoring zero actuals."""

    name = "mape"

    def _compute(self, y_true, y_pred, y_train):
        nz = y_true != 0
        if not nz.any():
            return np.nan
        return 100 * np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz]))


@METRICS.register("smape")
class SMAPE(BaseMetric):
    """Symmetric MAPE in % (0-200)."""

    name = "smape"

    def _compute(self, y_true, y_pred, y_train):
        denom = np.abs(y_true) + np.abs(y_pred)
        ratio = np.divide(
            2 * np.abs(y_true - y_pred), denom, out=np.zeros_like(denom), where=denom > 0
        )
        return 100 * np.mean(ratio)


@METRICS.register("mase")
class MASE(BaseMetric):
    """MAE scaled by the in-sample MAE of a seasonal-naive forecast (<1 beats it)."""

    name = "mase"

    def __init__(self, season_length: int = 1) -> None:
        self.season_length = season_length

    def _compute(self, y_true, y_pred, y_train):
        if y_train is None:
            raise ValueError("MASE needs y_train.")
        train = np.asarray(y_train, dtype=float)
        m = self.season_length
        if len(train) <= m:
            return np.nan
        scale = np.mean(np.abs(train[m:] - train[:-m]))
        return np.mean(np.abs(y_true - y_pred)) / scale if scale > 0 else np.nan


@METRICS.register("bias")
class Bias(BaseMetric):
    """Mean error (forecast - actual); positive = over-forecasting."""

    name = "bias"

    def _compute(self, y_true, y_pred, y_train):
        return np.mean(y_pred - y_true)


@METRICS.register("r2")
class R2(BaseMetric):
    name = "r2"
    greater_is_better = True

    def _compute(self, y_true, y_pred, y_train):
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        return 1 - np.sum((y_true - y_pred) ** 2) / ss_tot if ss_tot > 0 else np.nan


def get_metric(metric: str | BaseMetric, **kwargs) -> BaseMetric:
    if isinstance(metric, BaseMetric):
        return metric
    return METRICS.create(metric, **kwargs)


def interval_coverage(y_true, lower, upper) -> float:
    y_true, lower, upper = (np.asarray(a, dtype=float) for a in (y_true, lower, upper))
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def pinball_loss(y_true, y_quantile, q: float) -> float:
    diff = np.asarray(y_true, float) - np.asarray(y_quantile, float)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
