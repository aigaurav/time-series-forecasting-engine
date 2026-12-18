"""Reference forecasters. Any serious model has to beat these to be worth deploying."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsengine.models.base import MODELS, BaseForecaster
from tsengine.utils.validation import steps_per_period


class _HistoryForecaster(BaseForecaster):
    """Forecasts are a pure function of the stored history, so ``update`` is free."""

    def _fit(self, y: pd.Series) -> None:
        pass

    def _update(self, y_new: pd.Series) -> None:
        pass


@MODELS.register("naive")
class NaiveForecaster(_HistoryForecaster):
    """Repeat the last observed value."""

    min_train_size = 1

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        return np.repeat(self._y.iloc[-1], horizon)


@MODELS.register("seasonal_naive")
class SeasonalNaiveForecaster(_HistoryForecaster):
    """Repeat the last full season (default season = one day of observations)."""

    def __init__(self, season_length: int | None = None) -> None:
        self.season_length = season_length

    def _fit(self, y: pd.Series) -> None:
        self.season_length_ = self.season_length or steps_per_period(self.freq_, "1D")
        if len(y) < self.season_length_:
            raise ValueError(f"Need at least one season ({self.season_length_}) of data.")

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        m = self.season_length_
        last = self._y.to_numpy()[-m:]
        return last[np.arange(horizon) % m]


@MODELS.register("moving_average")
class MovingAverageForecaster(_HistoryForecaster):
    """Flat forecast at the mean of the last ``window`` observations."""

    def __init__(self, window: int = 24) -> None:
        self.window = window

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        return np.repeat(self._y.iloc[-self.window :].mean(), horizon)


@MODELS.register("drift")
class DriftForecaster(_HistoryForecaster):
    """Extrapolate the straight line between the first and last observation."""

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        values = self._y.to_numpy()
        slope = (values[-1] - values[0]) / max(len(values) - 1, 1)
        return values[-1] + slope * np.arange(1, horizon + 1)


@MODELS.register("seasonal_average")
class SeasonalAverageForecaster(_HistoryForecaster):
    """Average of the same seasonal slot over the last ``n_seasons`` seasons."""

    def __init__(self, season_length: int | None = None, n_seasons: int = 4) -> None:
        self.season_length = season_length
        self.n_seasons = n_seasons

    def _fit(self, y: pd.Series) -> None:
        self.season_length_ = self.season_length or steps_per_period(self.freq_, "1D")
        if len(y) < self.season_length_:
            raise ValueError(f"Need at least one season ({self.season_length_}) of data.")

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        m = self.season_length_
        k = min(self.n_seasons, len(self._y) // m)
        block = self._y.to_numpy()[-k * m :].reshape(k, m).mean(axis=0)
        return block[np.arange(horizon) % m]
