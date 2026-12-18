"""Machine-learning forecasters: XGBoost, LightGBM, Random Forest, Ridge, any sklearn regressor.

:class:`MLForecaster` holds all the time-series logic - feature construction, target
transformation, recursive or direct multi-step forecasting - and leaves exactly one abstract
method to subclasses: ``_build_regressor``. Integrating a new library is therefore a
five-line class (see :class:`XGBoostForecaster`).

Strategies
----------
``recursive``  one one-step-ahead model; each prediction is appended to the history and
               used as a lag for the next step.
``direct``     one model per horizon step *h*, trained to map the features available at the
               forecast origin to the value *h* steps later (no error feedback, more models).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from tsengine.features import (
    CalendarFeatures,
    FeaturePipeline,
    FourierFeatures,
    HolidayFeatures,
    LagFeatures,
    RollingFeatures,
)
from tsengine.models.base import MODELS, BaseForecaster
from tsengine.utils.validation import steps_per_period


def default_lags(freq) -> list[int]:
    """Short-term lags plus same-time-yesterday/last-week for sub-daily data."""
    day = steps_per_period(freq, "1D")
    if day >= 4:  # sub-daily
        week = 7 * day
        lags = [1, 2, 3, 4, 5, 6, day - 1, day, day + 1, 2 * day, week - 1, week, week + 1]
    else:  # daily or coarser
        lags = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]
    return sorted(set(lags))


def default_rolling_windows(freq) -> list[int]:
    day = steps_per_period(freq, "1D")
    return [max(3, day // 8), day] if day >= 4 else [7, 28]


class MLForecaster(BaseForecaster):
    """Abstract regression-based forecaster; subclasses supply the regressor."""

    #: library defaults merged under the user's ``model_params``
    default_model_params: dict[str, Any] = {}

    def __init__(
        self,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] | None = None,
        calendar: bool = True,
        fourier_periods: Sequence[str] | None = None,
        fourier_order: int = 3,
        holidays: bool = False,
        strategy: str = "recursive",
        direct_horizon: int | None = None,
        target_transform: str | None = None,
        max_train_size: int | None = None,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.calendar = calendar
        self.fourier_periods = fourier_periods
        self.fourier_order = fourier_order
        self.holidays = holidays
        self.strategy = strategy
        self.direct_horizon = direct_horizon
        self.target_transform = target_transform
        self.max_train_size = max_train_size
        self.model_params = model_params

    # ------------------------------------------------------------ extension
    @abstractmethod
    def _build_regressor(self):
        """Return a fresh, unfitted regressor with ``fit(X, y)`` / ``predict(X)``."""

    def _params(self) -> dict[str, Any]:
        return {**self.default_model_params, **(self.model_params or {})}

    # ------------------------------------------------------------- features
    def _build_features(self) -> FeaturePipeline:
        lags = list(self.lags) if self.lags else default_lags(self.freq_)
        windows = (
            list(self.rolling_windows)
            if self.rolling_windows is not None
            else default_rolling_windows(self.freq_)
        )
        features = [LagFeatures(lags)]
        if windows:
            features.append(RollingFeatures(windows))
        if self.calendar:
            features.append(CalendarFeatures())
        if self.fourier_periods:
            features.append(FourierFeatures(self.fourier_periods, self.fourier_order))
        if self.holidays:
            features.append(HolidayFeatures())
        return FeaturePipeline(features)

    def _forward(self, values):
        if self.target_transform is None:
            return values
        if self.target_transform == "log1p":
            return np.log1p(values)
        raise ValueError("target_transform must be None or 'log1p'.")

    def _inverse(self, values):
        return np.expm1(values) if self.target_transform == "log1p" else values

    # ------------------------------------------------------------------ fit
    def _fit(self, y: pd.Series) -> None:
        if self.strategy not in {"recursive", "direct"}:
            raise ValueError("strategy must be 'recursive' or 'direct'.")
        if self.target_transform == "log1p" and (y <= -1).any():
            raise ValueError("log1p target transform needs values > -1.")
        self.features_ = self._build_features()
        self.lookback_ = self.features_.lookback
        if self.max_train_size:
            y = y.iloc[-(self.max_train_size + self.lookback_) :]
        yt = self._forward(y)
        X = self.features_.transform(yt)
        self.feature_names_ = list(X.columns)
        if len(y) <= self.lookback_ + 10:
            raise ValueError(
                f"{self.name} needs more than {self.lookback_ + 10} observations "
                f"(feature lookback {self.lookback_}), got {len(y)}."
            )
        if self.strategy == "recursive":
            data = X.assign(__target=yt).dropna()
            self.regressor_ = self._build_regressor()
            self.regressor_.fit(data[self.feature_names_], data["__target"].to_numpy())
            self.regressors_ = [self.regressor_]
        else:
            if not self.direct_horizon:
                raise ValueError("strategy='direct' requires direct_horizon.")
            self.regressors_ = []
            for h in range(1, self.direct_horizon + 1):
                data = X.assign(__target=yt.shift(-(h - 1))).dropna()
                reg = self._build_regressor()
                reg.fit(data[self.feature_names_], data["__target"].to_numpy())
                self.regressors_.append(reg)
            self.regressor_ = self.regressors_[0]

    def _update(self, y_new: pd.Series) -> None:
        pass  # forecasts are recomputed from the (extended) history on every predict

    # -------------------------------------------------------------- predict
    def _feature_row(self, history: pd.Series) -> pd.DataFrame:
        return self.features_.transform(history).iloc[[-1]][self.feature_names_]

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        L = self.lookback_
        hist = self._forward(self._y.iloc[-L:])
        full_index = hist.index.append(index)
        values = np.concatenate([hist.to_numpy(), np.full(horizon, np.nan)])

        if self.strategy == "direct":
            if horizon > len(self.regressors_):
                raise ValueError(
                    f"Direct model was trained for {len(self.regressors_)} steps, asked {horizon}."
                )
            row = self._feature_row(pd.Series(values[: L + 1], index=full_index[: L + 1]))
            preds = np.array([reg.predict(row)[0] for reg in self.regressors_[:horizon]])
            return self._inverse(preds)

        for i in range(horizon):
            window = pd.Series(values[i : L + i + 1], index=full_index[i : L + i + 1])
            values[L + i] = self.regressor_.predict(self._feature_row(window))[0]
        return self._inverse(values[L:])

    # -------------------------------------------------------------- insight
    @property
    def feature_importances_(self) -> pd.Series:
        self.check_is_fitted()
        reg = self.regressor_
        if hasattr(reg, "feature_importances_"):
            imp = np.asarray(reg.feature_importances_, dtype=float)
        elif hasattr(reg, "steps") and hasattr(reg.steps[-1][1], "coef_"):
            imp = np.abs(np.ravel(reg.steps[-1][1].coef_))
        elif hasattr(reg, "coef_"):
            imp = np.abs(np.ravel(reg.coef_))
        else:
            raise AttributeError(f"{type(reg).__name__} exposes no importances.")
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


@MODELS.register("xgboost")
class XGBoostForecaster(MLForecaster):
    """Gradient-boosted trees via XGBoost."""

    default_model_params = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": 42,
    }

    def _build_regressor(self):
        from xgboost import XGBRegressor

        return XGBRegressor(**self._params())


@MODELS.register("lightgbm")
class LightGBMForecaster(MLForecaster):
    """Gradient-boosted trees via LightGBM (leaf-wise growth, fast on large data)."""

    default_model_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": 4,
        "random_state": 42,
        "verbose": -1,
    }

    def _build_regressor(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**self._params())


@MODELS.register("random_forest")
class RandomForestForecaster(MLForecaster):
    """Bagged regression trees (scikit-learn)."""

    default_model_params = {
        "n_estimators": 200,
        "min_samples_leaf": 2,
        "max_features": 0.5,
        "n_jobs": 4,
        "random_state": 42,
    }

    def _build_regressor(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**self._params())


@MODELS.register("ridge")
class RidgeForecaster(MLForecaster):
    """Standardised linear autoregression with L2 regularisation."""

    default_model_params = {"alpha": 1.0}

    def _build_regressor(self):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(**self._params()))


@MODELS.register("sklearn")
class SklearnForecaster(MLForecaster):
    """Adapter that turns *any* scikit-learn-compatible regressor into a forecaster.

    >>> from sklearn.neighbors import KNeighborsRegressor
    >>> SklearnForecaster(regressor=KNeighborsRegressor(10))  # doctest: +SKIP
    """

    def __init__(self, regressor=None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.regressor = regressor

    @classmethod
    def _get_param_names(cls) -> list[str]:
        return ["regressor", *MLForecaster._get_param_names()]

    def _build_regressor(self):
        from sklearn.base import clone

        if self.regressor is None:
            raise ValueError("SklearnForecaster needs a `regressor`.")
        return clone(self.regressor)

    @property
    def name(self) -> str:
        if self.regressor is None:
            return "Sklearn"
        return type(self.regressor).__name__
