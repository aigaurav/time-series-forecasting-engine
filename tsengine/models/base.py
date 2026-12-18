"""The abstract forecaster contract every model implements.

:class:`BaseForecaster` is a *template method* class: the public, polymorphic methods
``fit``, ``predict`` and ``update`` do validation and bookkeeping once, then delegate to the
small protected hooks ``_fit``, ``_predict`` and ``_update`` that each model overrides.
Because the backtester, the anomaly detectors, the ensemble and the CLI only talk to the
public methods, any new model - statistical, tree-based, neural - plugs in by subclassing
and registering itself with ``@MODELS.register("name")``.
"""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from tsengine.base import BaseEstimator
from tsengine.utils.registry import Registry
from tsengine.utils.validation import check_positive_int, check_series, future_index

MODELS: Registry[BaseForecaster] = Registry("model")


class BaseForecaster(BaseEstimator):
    """Abstract univariate forecaster.

    Fitted attributes (set by ``fit``):

    ``freq_``    pandas offset of the training data
    ``cutoff_``  last timestamp seen (forecasts start one step after it)
    """

    #: models that need at least this many observations to fit
    min_train_size: int = 2
    #: whether the model can produce prediction intervals natively
    supports_intervals: bool = False

    # ---------------------------------------------------------------- public
    def fit(self, y: pd.Series) -> BaseForecaster:
        """Fit on a regular, gap-free series and return ``self``."""
        y = check_series(y, allow_nan=False, min_length=self.min_train_size)
        if y.index.freq is None:
            raise ValueError(
                "The series must be regularly sampled; use tsengine.utils.regularize() "
                "and an imputer first."
            )
        self.freq_ = to_offset(y.index.freq)
        self._y = y
        self.cutoff_ = y.index[-1]
        self._fit(y)
        self._is_fitted = True
        return self

    def predict(self, horizon: int) -> pd.Series:
        """Forecast the next ``horizon`` steps after ``cutoff_``."""
        self.check_is_fitted()
        horizon = check_positive_int(horizon, "horizon")
        index = future_index(self.cutoff_, self.freq_, horizon)
        values = np.asarray(self._predict(horizon, index), dtype=float).reshape(-1)
        if len(values) != horizon:
            raise RuntimeError(f"{self.name} returned {len(values)} values for horizon {horizon}.")
        return pd.Series(values, index=index, name=self.name)

    def update(self, y_new: pd.Series, refit: bool = False) -> BaseForecaster:
        """Feed observations that arrived after ``cutoff_`` without (necessarily) refitting.

        The next ``predict`` then starts after the new data. Models whose forecast is a
        pure function of recent history (baselines, ML models) just extend their history;
        models with internal state override ``_update``.
        """
        self.check_is_fitted()
        y_new = check_series(y_new, allow_nan=False)
        if len(y_new) == 0:
            return self
        if y_new.index[0] <= self.cutoff_:
            raise ValueError("update() expects observations strictly after the current cutoff.")
        combined = pd.concat([self._y, y_new])
        combined.index = pd.DatetimeIndex(combined.index, freq=self.freq_)
        if refit:
            return self.fit(combined)
        self._y = combined
        self.cutoff_ = combined.index[-1]
        self._update(y_new)
        return self

    def fit_predict(self, y: pd.Series, horizon: int) -> pd.Series:
        return self.fit(y).predict(horizon)

    def predict_interval(self, horizon: int, coverage: float = 0.9) -> pd.DataFrame:
        raise NotImplementedError(
            f"{self.name} has no native intervals; wrap it in ConformalForecaster."
        )

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> BaseForecaster:
        obj = joblib.load(path)
        if not isinstance(obj, BaseForecaster):
            raise TypeError(f"{path} does not contain a forecaster.")
        return obj

    # ------------------------------------------------------------------ hooks
    @abstractmethod
    def _fit(self, y: pd.Series) -> None:
        """Learn from the validated training series."""

    @abstractmethod
    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        """Return ``horizon`` point forecasts for ``index``."""

    def _update(self, y_new: pd.Series) -> None:
        """Default: re-estimate on the extended history. Cheap models override this."""
        self._fit(self._y)

    # ----------------------------------------------------------------- naming
    @property
    def name(self) -> str:
        label = getattr(self, "label", None)
        if label:
            return str(label)
        cls = type(self).__name__
        return (
            cls[: -len("Forecaster")] if cls.endswith("Forecaster") and cls != "Forecaster" else cls
        )


def create_model(name: str, **params) -> BaseForecaster:
    """Instantiate a registered model by name: ``create_model("xgboost", lags=[1, 48])``."""
    return MODELS.create(name, **params)


def list_models() -> list[str]:
    return MODELS.names()
