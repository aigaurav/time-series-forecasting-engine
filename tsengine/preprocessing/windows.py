"""Rolling-window generation.

Two complementary responsibilities live here:

* **Window splitters** (:class:`ExpandingWindowSplitter`, :class:`SlidingWindowSplitter`)
  produce the train/test folds that drive backtesting. Every fold's test window lies
  strictly after its training window, so there is no look-ahead leakage.
* :class:`SupervisedWindowGenerator` turns a series into a supervised ``(X, Y)`` matrix of
  lag windows and multi-step targets, used by window-based models and detectors.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from tsengine.base import BaseEstimator
from tsengine.utils.registry import Registry
from tsengine.utils.validation import check_positive_int, check_series

SPLITTERS: Registry[BaseWindowSplitter] = Registry("splitter")


@dataclass(frozen=True)
class WindowSplit:
    """One backtest fold, expressed as integer positions into the series."""

    fold: int
    train: slice
    test: slice

    @property
    def train_size(self) -> int:
        return self.train.stop - self.train.start

    @property
    def horizon(self) -> int:
        return self.test.stop - self.test.start


class BaseWindowSplitter(BaseEstimator):
    """Generates successive (train, test) windows that move forward in time."""

    def __init__(self, horizon: int, step: int | None = None, n_folds: int | None = None) -> None:
        self.horizon = horizon
        self.step = step
        self.n_folds = n_folds

    def _cutoffs(self, n: int, min_train: int) -> np.ndarray:
        horizon = check_positive_int(self.horizon, "horizon")
        step = check_positive_int(self.step or horizon, "step")
        cutoffs = np.arange(min_train, n - horizon + 1, step)
        if self.n_folds is not None:
            cutoffs = cutoffs[-check_positive_int(self.n_folds, "n_folds") :]
        if len(cutoffs) == 0:
            raise ValueError(
                f"Series of length {n} is too short for train size {min_train} "
                f"and horizon {horizon}."
            )
        return cutoffs

    @abstractmethod
    def split(self, y: pd.Series) -> Iterator[WindowSplit]:
        """Yield folds in chronological order."""

    def get_n_splits(self, y: pd.Series) -> int:
        return sum(1 for _ in self.split(y))

    def describe(self, y: pd.Series) -> pd.DataFrame:
        """A table with the timestamps bounding every fold."""
        y = check_series(y)
        rows = []
        for s in self.split(y):
            rows.append(
                {
                    "fold": s.fold,
                    "train_start": y.index[s.train.start],
                    "train_end": y.index[s.train.stop - 1],
                    "test_start": y.index[s.test.start],
                    "test_end": y.index[s.test.stop - 1],
                    "train_size": s.train_size,
                }
            )
        return pd.DataFrame(rows).set_index("fold")


@SPLITTERS.register("expanding")
class ExpandingWindowSplitter(BaseWindowSplitter):
    """Training window grows from ``initial_train_size`` to include all past data."""

    def __init__(
        self,
        initial_train_size: int,
        horizon: int,
        step: int | None = None,
        n_folds: int | None = None,
    ) -> None:
        super().__init__(horizon=horizon, step=step, n_folds=n_folds)
        self.initial_train_size = initial_train_size

    def split(self, y: pd.Series) -> Iterator[WindowSplit]:
        n = len(y)
        start = check_positive_int(self.initial_train_size, "initial_train_size")
        for fold, cutoff in enumerate(self._cutoffs(n, start)):
            yield WindowSplit(
                fold, slice(0, int(cutoff)), slice(int(cutoff), int(cutoff) + self.horizon)
            )


@SPLITTERS.register("sliding")
class SlidingWindowSplitter(BaseWindowSplitter):
    """Fixed-length training window that slides forward (adapts faster to drift)."""

    def __init__(
        self,
        train_size: int,
        horizon: int,
        step: int | None = None,
        n_folds: int | None = None,
    ) -> None:
        super().__init__(horizon=horizon, step=step, n_folds=n_folds)
        self.train_size = train_size

    def split(self, y: pd.Series) -> Iterator[WindowSplit]:
        n = len(y)
        size = check_positive_int(self.train_size, "train_size")
        for fold, cutoff in enumerate(self._cutoffs(n, size)):
            cutoff = int(cutoff)
            yield WindowSplit(
                fold, slice(cutoff - size, cutoff), slice(cutoff, cutoff + self.horizon)
            )


class SupervisedWindowGenerator(BaseEstimator):
    """Turn a series into lag windows ``X`` (``window`` values) and targets ``Y``.

    Row *i* of ``X`` holds ``y[t-window : t]`` and row *i* of ``Y`` holds
    ``y[t : t+horizon]``; the returned index is the timestamp ``t`` of the first target.
    """

    def __init__(self, window: int, horizon: int = 1, stride: int = 1) -> None:
        self.window = window
        self.horizon = horizon
        self.stride = stride

    def transform(self, y: pd.Series) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        y = check_series(y, allow_nan=False)
        w = check_positive_int(self.window, "window")
        h = check_positive_int(self.horizon, "horizon")
        values = y.to_numpy()
        if len(values) < w + h:
            raise ValueError(f"Need at least window+horizon={w + h} points, got {len(values)}.")
        blocks = sliding_window_view(values, w + h)[:: self.stride]
        index = y.index[w : len(values) - h + 1][:: self.stride]
        return blocks[:, :w].copy(), blocks[:, w:].copy(), index

    def windows(self, y: pd.Series) -> pd.DataFrame:
        """Trailing windows (no targets) indexed by the window's *last* timestamp."""
        y = check_series(y, allow_nan=False)
        w = check_positive_int(self.window, "window")
        blocks = sliding_window_view(y.to_numpy(), w)[:: self.stride]
        index = y.index[w - 1 :][:: self.stride]
        cols = [f"t-{w - 1 - i}" for i in range(w)]
        return pd.DataFrame(blocks, index=index, columns=cols)
