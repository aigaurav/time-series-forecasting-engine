import numpy as np
import pandas as pd
import pytest

from tsengine.backtesting import Backtester, ModelBenchmark
from tsengine.metrics import MASE, METRICS, get_metric, interval_coverage, pinball_loss
from tsengine.models import NaiveForecaster, RidgeForecaster, SeasonalNaiveForecaster
from tsengine.preprocessing import ExpandingWindowSplitter, SlidingWindowSplitter


def test_metric_values():
    y, p = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 2.0])
    assert get_metric("mae")(y, p) == pytest.approx(1.0)
    assert get_metric("rmse")(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert get_metric("mape")(y, p) == pytest.approx(100 * (1 + 0 + 0.5) / 3)
    assert get_metric("bias")(y, p) == pytest.approx(-1 / 3)
    assert get_metric("smape")(np.zeros(2), np.zeros(2)) == 0
    assert MASE(1)(y, p, y_train=[1, 2, 3, 4]) == pytest.approx(1.0)
    assert get_metric("r2")(y, y) == 1.0 and get_metric("r2").greater_is_better
    with pytest.raises(ValueError):
        get_metric("mae")([1, 2], [1])
    with pytest.raises(ValueError):
        MASE()(y, p)
    assert set(METRICS.names()) >= {"mae", "rmse", "mape", "smape", "mase", "bias", "r2"}
    assert interval_coverage([1, 5], [0, 0], [2, 2]) == 0.5
    assert pinball_loss([1.0], [0.0], 0.9) == pytest.approx(0.9)


def test_backtester_produces_one_row_per_forecast(hourly):
    sp = ExpandingWindowSplitter(600, horizon=24, step=24, n_folds=5)
    res = Backtester(SeasonalNaiveForecaster(24), sp).run(hourly)
    assert len(res.forecasts) == 5 * 24
    assert res.forecasts.step.min() == 1 and res.forecasts.step.max() == 24
    assert (res.forecasts.timestamp > res.forecasts.cutoff).all()  # no look-ahead
    by_fold = res.metrics_by_fold()
    assert list(by_fold.columns) == ["cutoff", "mae", "rmse", "smape", "mase"]
    s = res.summary()
    assert s["n_folds"] == 5 and s["mae"] > 0
    assert len(res.metrics_by_step()) == 24
    assert len(res.residuals()) == 120 and res.predictions().name == "SeasonalNaive"


def test_naive_backtest_matches_manual_computation(small):
    res = Backtester(NaiveForecaster(), ExpandingWindowSplitter(5, horizon=2, step=2)).run(small)
    # cutoff values 4 and 6 -> forecasts [4,4] vs [5,6] and [6,6] vs [7,8]
    np.testing.assert_allclose(res.forecasts.y_pred, [4, 4, 6, 6])
    assert res.metrics_by_fold().mae.tolist() == [1.5, 1.5]


@pytest.mark.parametrize("refit", [True, False, 2])
def test_refit_policies_give_same_forecasts_for_history_models(refit, hourly):
    sp = SlidingWindowSplitter(500, horizon=12, step=12, n_folds=4)
    base = Backtester(SeasonalNaiveForecaster(24), sp, refit=True).run(hourly).forecasts
    other = Backtester(SeasonalNaiveForecaster(24), sp, refit=refit).run(hourly).forecasts
    np.testing.assert_allclose(base.y_pred, other.y_pred)


def test_refit_count(hourly):
    sp = ExpandingWindowSplitter(600, horizon=24, n_folds=6)
    fits = []

    class Counting(NaiveForecaster):
        def _fit(self, y):
            fits.append(len(y))

    Backtester(Counting(), sp, refit=3).run(hourly)
    assert len(fits) == 2  # folds 0 and 3


def test_benchmark_leaderboard_sorted(hourly):
    sp = ExpandingWindowSplitter(700, horizon=24, step=48, n_folds=3)
    bench = ModelBenchmark(
        {
            "naive": NaiveForecaster(),
            "snaive": SeasonalNaiveForecaster(24),
            "ridge": RidgeForecaster(lags=[1, 24, 168]),
        },
        sp,
        rank_by="mae",
    )
    board = bench.run(hourly)
    assert board["mae"].is_monotonic_increasing
    assert board.index[-1] == "naive"
    assert set(bench.predictions().columns) == {"naive", "snaive", "ridge"}
    assert isinstance(bench.results["ridge"].forecasts, pd.DataFrame)
