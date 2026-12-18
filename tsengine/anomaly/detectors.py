"""Anomaly detectors behind one polymorphic ``fit`` / ``score`` / ``detect`` interface.

Every detector produces a *raw* deviation per timestamp (``_raw_scores``). The base class
turns raw values into robust z-scores using the median and MAD learned during ``fit``
(optionally smoothed), then flags points above ``threshold``. Scores from different
detectors are therefore on one comparable scale, which is what lets
:class:`EnsembleAnomalyDetector` combine them.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tsengine.base import BaseEstimator
from tsengine.models.base import BaseForecaster
from tsengine.utils.registry import Registry
from tsengine.utils.validation import check_series, steps_per_period

DETECTORS: Registry[BaseAnomalyDetector] = Registry("detector")

_MAD_TO_STD = 1.4826


@dataclass
class AnomalyResult:
    """Scores and flags produced by a detector."""

    values: pd.Series
    scores: pd.Series
    flags: pd.Series
    threshold: float
    detector: str
    extras: dict = field(default_factory=dict)

    @property
    def anomalies(self) -> pd.DataFrame:
        f = self.flags.reindex(self.values.index, fill_value=False).astype(bool)
        return pd.DataFrame(
            {"value": self.values[f], "score": self.scores.reindex(self.values.index)[f]}
        )

    def events(self, max_gap: int = 1) -> pd.DataFrame:
        """Merge flagged points into events; points ``<= max_gap`` steps apart are joined."""
        return flags_to_events(self.flags, self.scores, max_gap=max_gap)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"value": self.values, "score": self.scores, "is_anomaly": self.flags})


def flags_to_events(
    flags: pd.Series, scores: pd.Series | None = None, max_gap: int = 1
) -> pd.DataFrame:
    flags = flags.fillna(False).astype(bool)
    pos = np.flatnonzero(flags.to_numpy())
    cols = ["start", "end", "n_points", "peak_time", "peak_score"]
    if len(pos) == 0:
        return pd.DataFrame(columns=cols)
    breaks = np.flatnonzero(np.diff(pos) > max_gap)
    starts = np.r_[pos[0], pos[breaks + 1]]
    ends = np.r_[pos[breaks], pos[-1]]
    rows = []
    for s, e in zip(starts, ends, strict=True):
        seg = flags.index[s : e + 1]
        if scores is not None:
            sc = scores.reindex(seg)
            peak = sc.idxmax() if sc.notna().any() else seg[0]
            peak_score = float(sc.max())
        else:
            peak, peak_score = seg[0], np.nan
        rows.append(
            {
                "start": flags.index[s],
                "end": flags.index[e],
                "n_points": int(flags.iloc[s : e + 1].sum()),
                "peak_time": peak,
                "peak_score": peak_score,
            }
        )
    return pd.DataFrame(rows, columns=cols)


class BaseAnomalyDetector(BaseEstimator):
    """Template: raw deviations -> robust z-scores -> optional smoothing -> threshold."""

    #: two-sided detectors flag large deviations of either sign
    two_sided: bool = True
    #: raw scores already on the robust-z scale (e.g. ensembles) skip re-normalisation
    normalize: bool = True

    def __init__(self, threshold: float = 4.0, smoothing: int = 1) -> None:
        self.threshold = threshold
        self.smoothing = smoothing

    # ------------------------------------------------------------------ public
    def fit(self, y: pd.Series) -> BaseAnomalyDetector:
        y = check_series(y)
        self._fit(y)
        raw = self._raw_scores(y)
        clean = raw.dropna()
        if clean.empty:
            raise ValueError(f"{type(self).__name__} produced no scores; is the series too short?")
        if self.normalize:
            self.center_ = float(clean.median())
            mad = float((clean - self.center_).abs().median()) * _MAD_TO_STD
            self.scale_ = mad if mad > 0 else float(clean.std() or 1.0)
        else:
            self.center_, self.scale_ = 0.0, 1.0
        self.train_raw_scores_ = raw
        self._is_fitted = True
        return self

    def score(self, y: pd.Series, _raw: pd.Series | None = None) -> pd.Series:
        self.check_is_fitted()
        y = check_series(y)
        raw = self._raw_scores(y) if _raw is None else _raw
        z = (raw - self.center_) / self.scale_
        z = z.abs() if self.two_sided else z.clip(lower=0)
        if self.smoothing and self.smoothing > 1:
            z = z.rolling(self.smoothing, center=True, min_periods=1).mean()
        return z.rename("score")

    def detect(self, y: pd.Series, _raw: pd.Series | None = None) -> AnomalyResult:
        y = check_series(y)
        scores = self.score(y, _raw=_raw)
        flags = (scores > self.threshold).fillna(False).rename("is_anomaly")
        return AnomalyResult(y, scores, flags, float(self.threshold), self.name, self._extras())

    def fit_detect(self, y: pd.Series) -> AnomalyResult:
        """Fit and detect on the same series, re-using the raw scores computed in ``fit``."""
        self.fit(y)
        return self.detect(y, _raw=self.train_raw_scores_)

    # ------------------------------------------------------------------ hooks
    def _fit(self, y: pd.Series) -> None:  # noqa: B027 - optional hook
        """Learn detector-specific state (most detectors are unsupervised and stateless)."""

    @abstractmethod
    def _raw_scores(self, y: pd.Series) -> pd.Series:
        """Deviation per timestamp (NaN where it cannot be computed)."""

    def _extras(self) -> dict:
        return {}

    @property
    def name(self) -> str:
        cls = type(self).__name__
        return cls[: -len("Detector")] if cls.endswith("Detector") else cls


@DETECTORS.register("rolling_zscore")
class RollingZScoreDetector(BaseAnomalyDetector):
    """Distance from the trailing rolling median in units of a robust trailing spread (IQR).

    With ``seasonal_lag`` (e.g. one week of observations) the series is first
    seasonally differenced, so the regular daily/weekly cycle is not mistaken for anomalies.
    """

    def __init__(
        self,
        window: int = 48,
        seasonal_lag: int | None = None,
        threshold: float = 4.0,
        smoothing: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, smoothing=smoothing)
        self.window = window
        self.seasonal_lag = seasonal_lag

    def _raw_scores(self, y: pd.Series) -> pd.Series:
        x = y - y.shift(self.seasonal_lag) if self.seasonal_lag else y
        past = x.shift(1).rolling(self.window, min_periods=max(3, self.window // 2))
        # robust spread (IQR -> sigma) so earlier spikes in the window don't mask new ones
        spread = ((past.quantile(0.75) - past.quantile(0.25)) / 1.349).replace(0, np.nan)
        return (x - past.median()) / spread


@DETECTORS.register("stl")
class STLResidualDetector(BaseAnomalyDetector):
    """Residual of a robust STL decomposition (trend + one seasonality removed)."""

    def __init__(
        self,
        period: int | None = None,
        robust: bool = True,
        threshold: float = 4.0,
        smoothing: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, smoothing=smoothing)
        self.period = period
        self.robust = robust

    def _raw_scores(self, y: pd.Series) -> pd.Series:
        from statsmodels.tsa.seasonal import STL

        period = self.period or steps_per_period(y.index.freq or pd.infer_freq(y.index), "1D")
        filled = y.interpolate(method="time", limit_direction="both")
        res = STL(filled.to_numpy(), period=period, robust=self.robust).fit()
        return pd.Series(res.resid, index=y.index).where(y.notna())


@DETECTORS.register("forecast_residual")
class ForecastResidualDetector(BaseAnomalyDetector):
    """Flags points the forecaster could not anticipate - works with *any* forecaster.

    The series is replayed walk-forward: every ``horizon`` steps the model forecasts the
    next ``horizon`` values from data it has already seen; the model is refitted every
    ``refit_every`` windows and otherwise just ``update``-d. The raw score is the
    forecast error, optionally relative to the forecast level (``relative=True``) so
    that busy and quiet periods are judged on the same scale. ``residual_window`` averages the
    signed error over the trailing window, which targets *sustained* deviations (a holiday,
    a storm) rather than single noisy observations.
    """

    def __init__(
        self,
        forecaster: BaseForecaster,
        horizon: int = 48,
        initial_train_size: int | None = None,
        refit_every: int = 7,
        relative: bool = True,
        residual_window: int = 1,
        threshold: float = 4.0,
        smoothing: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, smoothing=smoothing)
        self.forecaster = forecaster
        self.horizon = horizon
        self.initial_train_size = initial_train_size
        self.refit_every = refit_every
        self.relative = relative
        self.residual_window = residual_window

    def _raw_scores(self, y: pd.Series) -> pd.Series:
        from tsengine.backtesting import Backtester
        from tsengine.preprocessing.windows import ExpandingWindowSplitter

        y_clean = y.interpolate(method="time", limit_direction="both")
        initial = self.initial_train_size or max(len(y) // 4, 2 * self.horizon)
        splitter = ExpandingWindowSplitter(initial, self.horizon, step=self.horizon)
        result = Backtester(
            self.forecaster, splitter, metrics=("mae",), refit=self.refit_every
        ).run(y_clean)
        f = result.forecasts.set_index("timestamp")
        err = f.y_true - f.y_pred
        if self.relative:
            level = f.y_pred.abs().clip(lower=f.y_true.abs().median() * 0.05)
            err = err / level
        if self.residual_window > 1:  # sustained deviations, not single noisy points (causal)
            err = err.rolling(self.residual_window, min_periods=1).mean()
        self.predictions_ = f.y_pred.reindex(y.index)
        return err.reindex(y.index).where(y.notna())

    def _extras(self) -> dict:
        return {"predictions": getattr(self, "predictions_", None)}

    @property
    def name(self) -> str:
        return f"ForecastResidual({self.forecaster.name})"


@DETECTORS.register("isolation_forest")
class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest on trailing windows (shape + level + calendar context)."""

    two_sided = False

    def __init__(
        self,
        window: int = 48,
        n_estimators: int = 200,
        random_state: int = 42,
        threshold: float = 4.0,
        smoothing: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, smoothing=smoothing)
        self.window = window
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _features(self, y: pd.Series) -> pd.DataFrame:
        from tsengine.preprocessing.windows import SupervisedWindowGenerator

        filled = y.interpolate(method="time", limit_direction="both")
        win = SupervisedWindowGenerator(self.window).windows(filled)
        vals = win.to_numpy()
        feats = pd.DataFrame(
            {
                "last": vals[:, -1],
                "mean": vals.mean(axis=1),
                "std": vals.std(axis=1),
                "min": vals.min(axis=1),
                "max": vals.max(axis=1),
                "slope": vals[:, -1] - vals[:, 0],
                "hour": win.index.hour + win.index.minute / 60,
                "dayofweek": win.index.dayofweek,
            },
            index=win.index,
        )
        # the same clock slot one day earlier gives the model a "what is normal now" anchor
        lag_day = steps_per_period(y.index.freq or pd.infer_freq(y.index), "1D")
        feats["vs_yesterday"] = feats["mean"] - feats["mean"].shift(lag_day)
        return feats.dropna()

    def _fit(self, y: pd.Series) -> None:
        from sklearn.ensemble import IsolationForest

        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=1
        ).fit(self._features(y))

    def _raw_scores(self, y: pd.Series) -> pd.Series:
        feats = self._features(y)
        raw = pd.Series(-self.model_.score_samples(feats), index=feats.index)
        return raw.reindex(y.index)


@DETECTORS.register("ensemble")
class EnsembleAnomalyDetector(BaseAnomalyDetector):
    """Combines member detectors' robust z-scores (mean or max) - already comparable,
    so the combined score is thresholded directly without re-normalisation."""

    two_sided = False
    normalize = False

    def __init__(
        self,
        detectors: Sequence[BaseAnomalyDetector],
        combine: str = "mean",
        threshold: float = 4.0,
        smoothing: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, smoothing=smoothing)
        self.detectors = detectors
        self.combine = combine

    def _fit(self, y: pd.Series) -> None:
        self.detectors_ = [d.clone() for d in self.detectors]
        self._member_train_scores = []
        for d in self.detectors_:
            d.fit(y)
            self._member_train_scores.append(d.score(y, _raw=d.train_raw_scores_))
        self._train_index = y.index

    def _raw_scores(self, y: pd.Series) -> pd.Series:
        if getattr(self, "_member_train_scores", None) is not None and y.index.equals(
            self._train_index
        ):
            members = self._member_train_scores
        else:
            members = [d.score(y) for d in self.detectors_]
        frame = pd.concat(members, axis=1)
        if self.combine == "max":
            return frame.max(axis=1)
        if self.combine == "mean":
            return frame.mean(axis=1)
        raise ValueError("combine must be 'mean' or 'max'.")
