"""Missing-value imputation, encapsulated behind a single abstract interface.

All imputers share the :class:`BaseImputer` template:

``fit(y)``        learn whatever the strategy needs (e.g. a seasonal profile)
``transform(y)``  fill the gaps in ``y`` - observed values are *never* modified and any gap
                  the strategy cannot reach (e.g. at the very start) falls back to
                  nearest-value filling, so the output is always NaN-free.

Concrete strategies only implement ``_impute``; the bookkeeping lives in the base class.
:class:`ImputationBenchmark` scores any set of imputers by hiding known values.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
import pandas as pd

from tsengine.base import BaseTransformer
from tsengine.utils.registry import Registry
from tsengine.utils.validation import check_series, regularize, steps_per_period

IMPUTERS: Registry[BaseImputer] = Registry("imputer")


class BaseImputer(BaseTransformer):
    """Template for gap-filling strategies."""

    n_imputed_: int = 0

    def fit(self, y: pd.Series) -> BaseImputer:
        y = check_series(y)
        if y.notna().sum() == 0:
            raise ValueError("Cannot fit an imputer on an all-NaN series.")
        self._fit(y)
        self._is_fitted = True
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        self.check_is_fitted()
        y = check_series(y)
        if y.index.freq is None:  # missing timestamps -> explicit NaNs first
            y = regularize(y)
        mask = y.isna()
        self.n_imputed_ = int(mask.sum())
        if self.n_imputed_ == 0:
            return y.copy()
        filled = self._impute(y).astype(float)
        filled = filled.where(mask, y)  # observed values are kept verbatim
        filled = filled.interpolate(method="time", limit_area="inside").ffill().bfill()
        filled.name = y.name
        return filled

    @abstractmethod
    def _impute(self, y: pd.Series) -> pd.Series:
        """Return ``y`` with (some or all) NaNs replaced."""


@IMPUTERS.register("ffill")
class ForwardFillImputer(BaseImputer):
    """Carry the last observation forward (``limit`` caps the gap length filled)."""

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit

    def _impute(self, y: pd.Series) -> pd.Series:
        return y.ffill(limit=self.limit)


@IMPUTERS.register("linear")
class LinearInterpolationImputer(BaseImputer):
    """Time-aware linear (or other pandas) interpolation between neighbours."""

    def __init__(self, method: str = "time") -> None:
        self.method = method

    def _impute(self, y: pd.Series) -> pd.Series:
        return y.interpolate(method=self.method, limit_area="inside")


@IMPUTERS.register("rolling")
class RollingStatImputer(BaseImputer):
    """Fill each gap with a centred rolling statistic of its neighbourhood."""

    def __init__(self, window: int = 24, stat: str = "median") -> None:
        self.window = window
        self.stat = stat

    def _impute(self, y: pd.Series) -> pd.Series:
        if self.stat not in {"mean", "median"}:
            raise ValueError("stat must be 'mean' or 'median'.")
        roll = y.rolling(self.window, center=True, min_periods=1)
        return y.fillna(getattr(roll, self.stat)())


@IMPUTERS.register("seasonal")
class SeasonalInterpolationImputer(BaseImputer):
    """Seasonal profile x (or +) an interpolated local level.

    ``fit`` learns the mean value for every slot of the season (e.g. "Tuesday 08:30" for
    ``seasonality="weekly"``). ``transform`` measures how the observed data around a gap
    deviates from that profile, interpolates the deviation across the gap and re-applies
    the profile - so a missing afternoon gets an afternoon *shape* at the *level* of the
    surrounding days.

    ``mode``: ``"multiplicative"`` interpolates the ratio ``y / profile`` (cannot produce
    impossible negative values for positive data), ``"additive"`` the difference, and
    ``"auto"`` picks multiplicative when every observation is positive.
    ``level_window`` smooths the deviation with a centred rolling median before
    interpolating, so a single noisy point at a gap edge does not set the level of a
    multi-day fill. Fills are clipped to the observed range.
    """

    def __init__(
        self, seasonality: str = "weekly", mode: str = "auto", level_window: int | None = 0
    ) -> None:
        self.seasonality = seasonality
        self.mode = mode
        self.level_window = level_window

    def _slot(self, index: pd.DatetimeIndex) -> np.ndarray:
        seconds = (index.hour * 3600 + index.minute * 60 + index.second).to_numpy()
        if self.seasonality == "daily":
            return seconds
        if self.seasonality == "weekly":
            return index.dayofweek.to_numpy() * 86_400 + seconds
        if self.seasonality == "yearly":
            return index.dayofyear.to_numpy()
        raise ValueError("seasonality must be 'daily', 'weekly' or 'yearly'.")

    def _fit(self, y: pd.Series) -> None:
        if self.mode not in {"auto", "additive", "multiplicative"}:
            raise ValueError("mode must be 'auto', 'additive' or 'multiplicative'.")
        self.profile_ = y.groupby(self._slot(y.index)).mean()
        observed = y.dropna()
        self.mode_ = (
            ("multiplicative" if (observed > 0).all() else "additive")
            if self.mode == "auto"
            else self.mode
        )
        self.bounds_ = (float(observed.min()), float(observed.max()))

    def _impute(self, y: pd.Series) -> pd.Series:
        profile = pd.Series(self._slot(y.index), index=y.index).map(self.profile_)
        profile = profile.fillna(y.mean())  # slots never seen during fit
        mult = self.mode_ == "multiplicative" and (profile > 0).all()
        deviation = y / profile if mult else y - profile
        window = self.level_window
        if window is None:
            window = steps_per_period(y.index.freq, "1D")
        if window and window > 1:
            deviation = (
                deviation.rolling(window, center=True, min_periods=1).median().where(y.notna())
            )
        deviation = deviation.interpolate(method="time", limit_direction="both")
        filled = profile * deviation if mult else profile + deviation
        return filled.clip(*self.bounds_)


@IMPUTERS.register("stl")
class STLImputer(BaseImputer):
    """Iterative STL decomposition: fill = trend + seasonal of the reconstructed series."""

    def __init__(self, period: int | None = None, n_iter: int = 2, robust: bool = True) -> None:
        self.period = period
        self.n_iter = n_iter
        self.robust = robust

    def _impute(self, y: pd.Series) -> pd.Series:
        from statsmodels.tsa.seasonal import STL

        period = self.period or steps_per_period(y.index.freq, "1D")
        if period < 2 or len(y) < 2 * period + 1:
            return y.interpolate(method="time", limit_area="inside")
        mask = y.isna()
        current = y.interpolate(method="time", limit_direction="both")
        for _ in range(self.n_iter):
            res = STL(current.to_numpy(), period=period, robust=self.robust).fit()
            fitted = pd.Series(res.trend + res.seasonal, index=y.index)
            current = current.where(~mask, fitted)
        return current


class ImputationBenchmark:
    """Score imputers by hiding observed values and measuring reconstruction error.

    For every gap length, ``n_gaps`` non-overlapping runs of *observed* points are masked,
    each imputer is fitted on the masked series and the error on the hidden points is
    recorded. Real gaps in the data are left untouched and are never scored.
    """

    def __init__(
        self,
        imputers: dict[str, BaseImputer],
        gap_lengths: tuple[int, ...] = (1, 6, 24, 72),
        n_gaps: int = 30,
        random_state: int = 0,
    ) -> None:
        self.imputers = imputers
        self.gap_lengths = gap_lengths
        self.n_gaps = n_gaps
        self.random_state = random_state

    def _sample_gaps(self, observed: np.ndarray, length: int, rng) -> list[int]:
        n = len(observed)
        # a start is valid if the window and one point either side are observed
        ok = np.convolve(observed.astype(int), np.ones(length + 2, dtype=int), "valid")
        candidates = np.flatnonzero(ok == length + 2) + 1
        rng.shuffle(candidates)
        taken = np.zeros(n, dtype=bool)
        starts: list[int] = []
        for s in candidates:
            if not taken[max(0, s - 1) : s + length + 1].any():
                starts.append(int(s))
                taken[s : s + length] = True
            if len(starts) == self.n_gaps:
                break
        return starts

    def run(self, y: pd.Series) -> pd.DataFrame:
        y = check_series(y)
        if y.index.freq is None:
            y = regularize(y)
        rng = np.random.default_rng(self.random_state)
        observed = y.notna().to_numpy()
        rows = []
        for length in self.gap_lengths:
            starts = self._sample_gaps(observed, length, rng)
            if not starts:
                continue
            hide = np.zeros(len(y), dtype=bool)
            for s in starts:
                hide[s : s + length] = True
            masked = y.mask(hide)
            truth = y[hide]
            for name, imputer in self.imputers.items():
                est = imputer.clone().fit(masked).transform(masked)[hide]
                err = est.to_numpy() - truth.to_numpy()
                rows.append(
                    {
                        "imputer": name,
                        "gap_length": length,
                        "n_gaps": len(starts),
                        "mae": float(np.mean(np.abs(err))),
                        "rmse": float(np.sqrt(np.mean(err**2))),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def pivot(results: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
        return results.pivot(index="imputer", columns="gap_length", values=metric)
