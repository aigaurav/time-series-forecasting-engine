"""Classical statistical forecasters (statsmodels) behind the same polymorphic interface."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from tsengine.models.base import MODELS, BaseForecaster
from tsengine.utils.validation import steps_per_period


@MODELS.register("holt_winters")
class HoltWintersForecaster(BaseForecaster):
    """Triple exponential smoothing (level + trend + seasonality).

    ``max_train_size`` keeps refits fast on long, high-frequency series by fitting only on
    the most recent observations.
    """

    def __init__(
        self,
        seasonal_periods: int | None = None,
        trend: str | None = "add",
        seasonal: str | None = "add",
        damped_trend: bool = True,
        max_train_size: int | None = 4032,
    ) -> None:
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self.max_train_size = max_train_size

    def _fit(self, y: pd.Series) -> None:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        m = self.seasonal_periods or steps_per_period(self.freq_, "1D")
        values = y.to_numpy()
        if self.max_train_size:
            values = values[-self.max_train_size :]
        seasonal = self.seasonal if len(values) >= 2 * m else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                values,
                trend=self.trend,
                seasonal=seasonal,
                seasonal_periods=m if seasonal else None,
                damped_trend=self.damped_trend if self.trend else False,
                initialization_method="heuristic" if seasonal else "estimated",
            )
            self.result_ = model.fit()

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        return self.result_.forecast(horizon)


@MODELS.register("theta")
class ThetaForecaster(BaseForecaster):
    """The Theta method (M3 competition winner) with multiplicative/additive deseasonalising."""

    def __init__(
        self,
        period: int | None = None,
        deseasonalize: bool = True,
        method: str = "auto",
        max_train_size: int | None = 4032,
    ) -> None:
        self.period = period
        self.deseasonalize = deseasonalize
        self.method = method
        self.max_train_size = max_train_size

    def _fit(self, y: pd.Series) -> None:
        from statsmodels.tsa.forecasting.theta import ThetaModel

        period = self.period or steps_per_period(self.freq_, "1D")
        values = y.to_numpy()
        if self.max_train_size:
            values = values[-self.max_train_size :]
        deseason = self.deseasonalize and len(values) >= 2 * period
        method = self.method
        if method in ("auto", "multiplicative") and np.any(values <= 0):
            method = "additive"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result_ = ThetaModel(
                values, period=period, deseasonalize=deseason, method=method
            ).fit()

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray(self.result_.forecast(horizon))


@MODELS.register("arima")
class ARIMAForecaster(BaseForecaster):
    """ARIMA with Fourier terms for (possibly long) seasonality - dynamic harmonic regression.

    Long seasonal periods (48 or 336 steps) make SARIMA impractically slow; regressing on a
    few Fourier harmonics and modelling the remainder with a low-order ARIMA is the standard
    fast alternative.
    """

    supports_intervals = True

    def __init__(
        self,
        order: tuple[int, int, int] = (2, 0, 1),
        fourier_periods: tuple[str, ...] = ("1D", "7D"),
        fourier_order: int = 4,
        max_train_size: int | None = 2016,
    ) -> None:
        self.order = order
        self.fourier_periods = fourier_periods
        self.fourier_order = fourier_order
        self.max_train_size = max_train_size

    def _exog(self, index: pd.DatetimeIndex) -> np.ndarray | None:
        if not self.fourier_periods:
            return None
        from tsengine.features import FourierFeatures

        feats = FourierFeatures(self.fourier_periods, self.fourier_order)
        return feats.transform(pd.Series(0.0, index=index)).to_numpy()

    def _fit(self, y: pd.Series) -> None:
        from statsmodels.tsa.arima.model import ARIMA

        if self.max_train_size:
            y = y.iloc[-self.max_train_size :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result_ = ARIMA(
                y.to_numpy(), exog=self._exog(y.index), order=tuple(self.order), trend="c"
            ).fit()

    def _update(self, y_new: pd.Series) -> None:
        # keep the estimated coefficients, just extend the state with the new observations
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result_ = self.result_.append(y_new.to_numpy(), exog=self._exog(y_new.index))

    def _forecast(self, horizon: int, index: pd.DatetimeIndex):
        return self.result_.get_forecast(horizon, exog=self._exog(index))

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray(self._forecast(horizon, index).predicted_mean)

    def predict_interval(self, horizon: int, coverage: float = 0.9) -> pd.DataFrame:
        point = self.predict(horizon)
        ci = np.asarray(self._forecast(horizon, point.index).conf_int(alpha=1 - coverage))
        return pd.DataFrame(
            {"y_pred": point.to_numpy(), "lower": ci[:, 0], "upper": ci[:, 1]}, index=point.index
        )
