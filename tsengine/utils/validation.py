"""Input validation and time-index helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


def check_series(
    y: pd.Series | pd.DataFrame,
    *,
    allow_nan: bool = True,
    min_length: int = 1,
    name: str = "y",
) -> pd.Series:
    """Validate ``y`` and return a float ``pd.Series`` with a sorted, unique DatetimeIndex.

    If the index is perfectly regular its frequency is attached (``index.freq``), which
    the forecasters rely on to build future timestamps.
    """
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"{name} must be a Series or single-column DataFrame.")
        y = y.iloc[:, 0]
    if not isinstance(y, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(y).__name__}.")
    if not isinstance(y.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex, got {type(y.index).__name__}.")
    if y.index.has_duplicates:
        raise ValueError(f"{name} has duplicate timestamps.")
    if not y.index.is_monotonic_increasing:
        y = y.sort_index()
    if len(y) < min_length:
        raise ValueError(f"{name} needs at least {min_length} observations, got {len(y)}.")
    y = y.astype(float)
    if not allow_nan and y.isna().any():
        raise ValueError(
            f"{name} contains {int(y.isna().sum())} missing values; impute them first "
            "(see tsengine.preprocessing.imputation)."
        )
    if y.index.freq is None and len(y) >= 3:
        freq = pd.infer_freq(y.index)
        if freq is not None:
            y = y.copy()
            y.index = pd.DatetimeIndex(y.index, freq=freq)
    return y


def infer_freq(index: pd.DatetimeIndex) -> str | None:
    """Infer the sampling frequency, tolerating gaps (falls back to the modal spacing)."""
    if index.freq is not None:
        return index.freqstr
    if len(index) < 3:
        return None
    freq = pd.infer_freq(index)
    if freq is not None:
        return freq
    diffs = index.to_series().diff().dropna()
    if diffs.empty:
        return None
    step = diffs.mode().iloc[0]
    if step % pd.Timedelta(days=1) == pd.Timedelta(0):
        return f"{step.days}D" if step.days > 1 else "D"
    return to_offset(step).freqstr


def regularize(y: pd.Series, freq: str | None = None) -> pd.Series:
    """Re-index ``y`` onto a regular grid; missing timestamps become NaN."""
    y = check_series(y)
    freq = freq or infer_freq(y.index)
    if freq is None:
        raise ValueError("Could not infer a sampling frequency; pass `freq` explicitly.")
    full = pd.date_range(y.index[0], y.index[-1], freq=freq, name=y.index.name)
    return y.reindex(full).astype(float)


def future_index(last: pd.Timestamp, freq, horizon: int) -> pd.DatetimeIndex:
    """The ``horizon`` timestamps strictly after ``last``."""
    return pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]


def steps_per_period(freq, period: str = "1D") -> int:
    """How many observations of frequency ``freq`` fit into ``period`` (at least 1)."""
    offset = to_offset(freq)
    try:
        step = pd.Timedelta(offset)
    except (ValueError, TypeError):  # non-fixed offsets such as month-end
        step = pd.Timedelta(days=30)
    return max(1, int(round(pd.Timedelta(period) / step)))


def check_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)
