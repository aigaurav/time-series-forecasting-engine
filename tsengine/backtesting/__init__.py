"""Automated, leakage-free backtesting of any forecaster.

The :class:`Backtester` only relies on the polymorphic ``fit`` / ``update`` / ``predict``
contract, so the very same loop evaluates a seasonal-naive baseline, Holt-Winters,
XGBoost or an ensemble. :class:`ModelBenchmark` runs many models over identical folds
and returns a ranked leaderboard.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from tsengine.metrics import MASE, BaseMetric, get_metric
from tsengine.models.base import BaseForecaster
from tsengine.preprocessing.windows import BaseWindowSplitter
from tsengine.utils.validation import check_series, steps_per_period

DEFAULT_METRICS = ("mae", "rmse", "smape", "mase")


class BacktestResult:
    """All forecasts of one backtest plus helpers to aggregate them."""

    def __init__(
        self,
        model_name: str,
        forecasts: pd.DataFrame,
        folds: pd.DataFrame,
        y: pd.Series,
        metrics: Sequence[BaseMetric],
    ) -> None:
        self.model_name = model_name
        self.forecasts = forecasts
        self.folds = folds
        self.y = y
        self.metrics = list(metrics)

    def metrics_by_fold(self) -> pd.DataFrame:
        rows = []
        for fold, grp in self.forecasts.groupby("fold", sort=True):
            info = self.folds.loc[fold]
            train = self.y.loc[info.train_start : info.train_end].to_numpy()
            row = {"fold": fold, "cutoff": info.train_end}
            for m in self.metrics:
                row[m.name] = m(grp.y_true, grp.y_pred, y_train=train)
            rows.append(row)
        return pd.DataFrame(rows).set_index("fold")

    def metrics_by_step(self) -> pd.DataFrame:
        f = self.forecasts.assign(err=lambda d: d.y_pred - d.y_true)
        g = f.groupby("step")["err"]
        return pd.DataFrame(
            {
                "mae": g.apply(lambda e: e.abs().mean()),
                "rmse": g.apply(lambda e: np.sqrt((e**2).mean())),
            }
        )

    def summary(self) -> pd.Series:
        """Mean of each metric over folds, plus timing."""
        s = self.metrics_by_fold().drop(columns="cutoff").mean()
        s["fit_seconds"] = self.folds.fit_seconds.sum()
        s["predict_seconds"] = self.folds.predict_seconds.sum()
        s["n_folds"] = len(self.folds)
        s.name = self.model_name
        return s

    def residuals(self) -> pd.Series:
        """``actual - forecast`` per timestamp (latest fold wins if folds overlap)."""
        f = self.forecasts.drop_duplicates("timestamp", keep="last").set_index("timestamp")
        return (f.y_true - f.y_pred).rename("residual")

    def predictions(self) -> pd.Series:
        f = self.forecasts.drop_duplicates("timestamp", keep="last").set_index("timestamp")
        return f.y_pred.rename(self.model_name)

    def __repr__(self) -> str:
        return f"BacktestResult({self.model_name!r}, folds={len(self.folds)})"


class Backtester:
    """Walk-forward evaluation driven by a window splitter.

    Parameters
    ----------
    refit:
        ``True`` refits a fresh clone on every fold; ``False`` fits once on the first fold
        and afterwards only ``update``-s the model with newly observed data; an integer
        *k* refits every *k* folds (a common production compromise).
    season_length:
        Seasonality used by the MASE scale (defaults to one day of observations).
    """

    def __init__(
        self,
        forecaster: BaseForecaster,
        splitter: BaseWindowSplitter,
        metrics: Iterable[str | BaseMetric] = DEFAULT_METRICS,
        refit: bool | int = True,
        season_length: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.forecaster = forecaster
        self.splitter = splitter
        self.metrics = metrics
        self.refit = refit
        self.season_length = season_length
        self.verbose = verbose

    def _should_refit(self, fold: int, model: BaseForecaster | None) -> bool:
        if model is None or self.refit is True:
            return True
        if self.refit is False:
            return False
        k = int(self.refit)
        return k > 0 and fold % k == 0

    def _resolve_metrics(self, y: pd.Series) -> list[BaseMetric]:
        season = self.season_length or steps_per_period(y.index.freq, "1D")
        out = []
        for m in self.metrics:
            out.append(MASE(season) if m == "mase" else get_metric(m))
        return out

    def run(self, y: pd.Series) -> BacktestResult:
        y = check_series(y, allow_nan=False)
        model: BaseForecaster | None = None
        frames, folds = [], []
        for split in self.splitter.split(y):
            train, test = y.iloc[split.train], y.iloc[split.test]
            t0 = time.perf_counter()
            if self._should_refit(split.fold, model):
                model = self.forecaster.clone()
                model.fit(train)
            else:
                new = y.loc[(y.index > model.cutoff_) & (y.index <= train.index[-1])]
                model.update(new)
            t1 = time.perf_counter()
            pred = model.predict(len(test))
            t2 = time.perf_counter()
            frames.append(
                pd.DataFrame(
                    {
                        "fold": split.fold,
                        "cutoff": train.index[-1],
                        "timestamp": test.index,
                        "step": np.arange(1, len(test) + 1),
                        "y_true": test.to_numpy(),
                        "y_pred": pred.to_numpy(),
                    }
                )
            )
            folds.append(
                {
                    "fold": split.fold,
                    "train_start": train.index[0],
                    "train_end": train.index[-1],
                    "fit_seconds": t1 - t0,
                    "predict_seconds": t2 - t1,
                }
            )
            if self.verbose:
                print(f"[{model.name}] fold {split.fold} cutoff={train.index[-1]} ({t2 - t0:.2f}s)")
        return BacktestResult(
            model_name=self.forecaster.name,
            forecasts=pd.concat(frames, ignore_index=True),
            folds=pd.DataFrame(folds).set_index("fold"),
            y=y,
            metrics=self._resolve_metrics(y),
        )


class ModelBenchmark:
    """Backtest several models on identical folds and rank them."""

    def __init__(
        self,
        models: Mapping[str, BaseForecaster] | Sequence[BaseForecaster],
        splitter: BaseWindowSplitter,
        metrics: Iterable[str | BaseMetric] = DEFAULT_METRICS,
        refit: bool | int = True,
        rank_by: str = "mae",
        season_length: int | None = None,
        verbose: bool = False,
    ) -> None:
        if not isinstance(models, Mapping):
            models = {m.name: m for m in models}
        self.models = dict(models)
        self.splitter = splitter
        self.metrics = tuple(metrics)
        self.refit = refit
        self.rank_by = rank_by
        self.season_length = season_length
        self.verbose = verbose
        self.results: dict[str, BacktestResult] = {}

    def run(self, y: pd.Series) -> pd.DataFrame:
        rows = []
        for name, model in self.models.items():
            if self.verbose:
                print(f"Backtesting {name} ...", flush=True)
            res = Backtester(
                model, self.splitter, self.metrics, self.refit, self.season_length
            ).run(y)
            res.model_name = name
            self.results[name] = res
            s = res.summary()
            s.name = name
            rows.append(s)
        board = pd.DataFrame(rows)
        board.index.name = "model"
        return board.sort_values(
            self.rank_by, ascending=not get_metric(self.rank_by).greater_is_better
        )

    def predictions(self) -> pd.DataFrame:
        return pd.concat([r.predictions().rename(n) for n, r in self.results.items()], axis=1)


__all__ = ["DEFAULT_METRICS", "BacktestResult", "Backtester", "ModelBenchmark"]
