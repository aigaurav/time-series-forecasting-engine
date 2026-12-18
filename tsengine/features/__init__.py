"""Composable feature builders for machine-learning forecasters.

Each :class:`BaseFeature` maps a series to a feature frame aligned on the same index and
declares its ``lookback`` - how many past observations it needs to produce one row.
Features at time *t* only ever use values strictly before *t*, so they can be computed for a
future timestamp whose value is still unknown (that is what recursive forecasting does).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tsengine.base import BaseEstimator


class BaseFeature(BaseEstimator):
    """Stateless series -> DataFrame transformation."""

    @property
    def lookback(self) -> int:
        """Number of past observations required (0 for purely calendar features)."""
        return 0

    @abstractmethod
    def transform(self, y: pd.Series) -> pd.DataFrame:
        """Feature frame indexed like ``y``."""


class LagFeatures(BaseFeature):
    """``lag_k`` = value *k* steps ago."""

    def __init__(self, lags: Sequence[int] = (1, 2, 3)) -> None:
        self.lags = lags

    @property
    def lookback(self) -> int:
        return max(self.lags)

    def transform(self, y: pd.Series) -> pd.DataFrame:
        if any(k < 1 for k in self.lags):
            raise ValueError("Lags must be >= 1 to avoid leaking the target.")
        values = y.to_numpy()
        out = {}
        for k in self.lags:
            col = np.full(len(values), np.nan)
            if k < len(values):
                col[k:] = values[:-k]
            out[f"lag_{k}"] = col
        return pd.DataFrame(out, index=y.index)


class RollingFeatures(BaseFeature):
    """Rolling statistics over the ``window`` values ending ``shift`` steps ago."""

    def __init__(
        self,
        windows: Sequence[int] = (24,),
        stats: Sequence[str] = ("mean", "std", "min", "max"),
        shift: int = 1,
    ) -> None:
        self.windows = windows
        self.stats = stats
        self.shift = shift

    @property
    def lookback(self) -> int:
        return max(self.windows) + self.shift

    def transform(self, y: pd.Series) -> pd.DataFrame:
        if self.shift < 1:
            raise ValueError("shift must be >= 1 to avoid leaking the target.")
        shifted = y.shift(self.shift)
        out = {}
        for w in self.windows:
            roll = shifted.rolling(w, min_periods=w)
            for stat in self.stats:
                out[f"roll{w}_{stat}"] = getattr(roll, stat)()
        return pd.DataFrame(out, index=y.index)


class CalendarFeatures(BaseFeature):
    """Calendar attributes of the timestamp, optionally with sin/cos encodings."""

    _PERIODS = {
        "timeofday": 24.0,
        "hour": 24.0,
        "dayofweek": 7.0,
        "month": 12.0,
        "dayofyear": 365.25,
    }

    def __init__(
        self,
        attributes: Sequence[str] = ("timeofday", "dayofweek", "dayofyear", "is_weekend"),
        cyclical: bool = True,
    ) -> None:
        self.attributes = attributes
        self.cyclical = cyclical

    @staticmethod
    def _attribute(index: pd.DatetimeIndex, name: str) -> np.ndarray:
        if name == "timeofday":
            return (index.hour + index.minute / 60.0).to_numpy(dtype=float)
        if name == "is_weekend":
            return (index.dayofweek >= 5).astype(float)
        if name == "dayofmonth":
            return index.day.to_numpy(dtype=float)
        if hasattr(index, name):
            return np.asarray(getattr(index, name), dtype=float)
        raise ValueError(f"Unknown calendar attribute {name!r}.")

    def transform(self, y: pd.Series) -> pd.DataFrame:
        idx = y.index
        out = {}
        for name in self.attributes:
            values = self._attribute(idx, name)
            out[name] = values
            if self.cyclical and name in self._PERIODS:
                angle = 2 * np.pi * values / self._PERIODS[name]
                out[f"{name}_sin"] = np.sin(angle)
                out[f"{name}_cos"] = np.cos(angle)
        return pd.DataFrame(out, index=idx)


class FourierFeatures(BaseFeature):
    """Sin/cos harmonics of fixed calendar periods, e.g. ``periods=("1D", "7D")``."""

    def __init__(self, periods: Sequence[str] = ("1D", "7D"), order: int = 3) -> None:
        self.periods = periods
        self.order = order

    def transform(self, y: pd.Series) -> pd.DataFrame:
        idx = y.index.tz_localize(None) if y.index.tz is not None else y.index
        seconds = (idx - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
        out = {}
        for period in self.periods:
            p = pd.Timedelta(period).total_seconds()
            for k in range(1, self.order + 1):
                angle = 2 * np.pi * k * seconds / p
                out[f"fourier_{period}_sin{k}"] = np.sin(angle)
                out[f"fourier_{period}_cos{k}"] = np.cos(angle)
        return pd.DataFrame(out, index=y.index)


class HolidayFeatures(BaseFeature):
    """1.0 on (US federal) holidays, plus the day before/after flags."""

    def __init__(self, country: str = "US") -> None:
        self.country = country

    def transform(self, y: pd.Series) -> pd.DataFrame:
        if self.country != "US":
            raise ValueError("Only the US federal holiday calendar is bundled.")
        from pandas.tseries.holiday import USFederalHolidayCalendar

        days = y.index.normalize()
        hols = USFederalHolidayCalendar().holidays(
            days.min() - pd.Timedelta(days=1), days.max() + pd.Timedelta(days=1)
        )
        return pd.DataFrame(
            {
                "holiday": days.isin(hols).astype(float),
                "holiday_eve": (days + pd.Timedelta(days=1)).isin(hols).astype(float),
                "holiday_after": (days - pd.Timedelta(days=1)).isin(hols).astype(float),
            },
            index=y.index,
        )


class FeaturePipeline(BaseEstimator):
    """Concatenates the output of several features (composite pattern)."""

    def __init__(self, features: Sequence[BaseFeature]) -> None:
        self.features = features

    @property
    def lookback(self) -> int:
        return max((f.lookback for f in self.features), default=0)

    def transform(self, y: pd.Series) -> pd.DataFrame:
        if not self.features:
            raise ValueError("FeaturePipeline needs at least one feature.")
        return pd.concat([f.transform(y) for f in self.features], axis=1)


__all__ = [
    "BaseFeature",
    "CalendarFeatures",
    "FeaturePipeline",
    "FourierFeatures",
    "HolidayFeatures",
    "LagFeatures",
    "RollingFeatures",
]
