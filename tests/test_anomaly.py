import numpy as np
import pandas as pd
import pytest

from tsengine.anomaly import (
    DETECTORS,
    AnomalyEvaluator,
    EnsembleAnomalyDetector,
    ForecastResidualDetector,
    IsolationForestDetector,
    RollingZScoreDetector,
    STLResidualDetector,
    flags_to_events,
)
from tsengine.models import SeasonalNaiveForecaster


def _detectors():
    return {
        "rolling_zscore": RollingZScoreDetector(window=24, seasonal_lag=24, threshold=5),
        "stl": STLResidualDetector(period=24, threshold=5),
        "forecast_residual": ForecastResidualDetector(
            SeasonalNaiveForecaster(168),
            horizon=24,
            initial_train_size=336,
            relative=False,
            threshold=5,
        ),
        "isolation_forest": IsolationForestDetector(window=24, threshold=3),
        "ensemble": EnsembleAnomalyDetector(
            [STLResidualDetector(period=24), RollingZScoreDetector(window=24, seasonal_lag=24)],
            threshold=5,
        ),
    }


def test_all_registered_detectors_are_covered():
    assert set(DETECTORS.names()) == set(_detectors())


@pytest.mark.parametrize("name", list(_detectors()))
def test_detector_contract(name, anomalous):
    y, _ = anomalous
    det = _detectors()[name]
    res = det.fit_detect(y)
    assert res.scores.index.equals(y.index) and res.flags.dtype == bool
    assert (res.scores.dropna() >= 0).all()
    assert res.flags.sum() == (res.scores > det.threshold).sum()
    # detect() on new data uses the learned centre/scale and must agree with fit_detect
    again = det.detect(y)
    pd.testing.assert_series_equal(again.flags, res.flags)


@pytest.mark.parametrize("name", ["stl", "rolling_zscore", "forecast_residual", "ensemble"])
def test_detectors_find_injected_spikes(name, anomalous):
    y, truth = anomalous
    res = _detectors()[name].fit_detect(y)
    found = res.flags[truth].mean()
    false_rate = res.flags.drop(truth).mean()
    assert found >= 0.75, f"recall {found:.2f}"
    assert false_rate < 0.01


def test_smoothing_reduces_isolated_flags(anomalous):
    y, _ = anomalous
    raw = STLResidualDetector(period=24, threshold=3).fit_detect(y)
    smooth = STLResidualDetector(period=24, threshold=3, smoothing=6).fit_detect(y)
    assert smooth.scores.std() < raw.scores.std()


def test_flags_to_events_merges_close_points():
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    flags = pd.Series([0, 1, 1, 0, 1, 0, 0, 0, 1, 0], index=idx).astype(bool)
    scores = pd.Series(np.arange(10.0), index=idx)
    ev = flags_to_events(flags, scores, max_gap=2)
    assert len(ev) == 2
    assert ev.iloc[0].start == idx[1] and ev.iloc[0].end == idx[4] and ev.iloc[0].n_points == 3
    assert ev.iloc[0].peak_time == idx[4]
    assert len(flags_to_events(flags, max_gap=1)) == 3
    assert flags_to_events(flags & False).empty


def test_evaluator_event_level_scores():
    idx = pd.date_range("2024-01-01", periods=100, freq="h")
    windows = [(idx[10], idx[20]), (idx[60], idx[70])]
    flags = pd.Series(False, index=idx)
    flags.iloc[[12, 13, 40]] = True  # hits window 1, one false event, misses window 2
    m = AnomalyEvaluator(windows, max_gap=2).evaluate(flags)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["false_events"] == 1
    assert m["windows_detected"] == "1/2"
    # burn-in drops the first window and the early false event
    late = AnomalyEvaluator(windows).evaluate(flags, start=idx[50])
    assert late["recall"] == 0.0 and late["n_events"] == 0
    lab = AnomalyEvaluator(windows).label_series(idx)
    assert lab.sum() == 22


def test_result_helpers(anomalous):
    y, _ = anomalous
    res = STLResidualDetector(period=24, threshold=5).fit_detect(y)
    assert set(res.anomalies.columns) == {"value", "score"}
    assert len(res.anomalies) == res.flags.sum()
    assert list(res.to_frame().columns) == ["value", "score", "is_anomaly"]
