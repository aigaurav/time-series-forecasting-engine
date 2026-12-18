import numpy as np
import pandas as pd
import pytest

from tsengine.preprocessing import (
    IMPUTERS,
    ExpandingWindowSplitter,
    ImputationBenchmark,
    SlidingWindowSplitter,
    SupervisedWindowGenerator,
)


@pytest.mark.parametrize("name", IMPUTERS.names())
def test_every_imputer_fills_all_gaps_and_keeps_observed_values(name, hourly_gappy):
    imp = IMPUTERS.create(name)
    out = imp.fit(hourly_gappy).transform(hourly_gappy)
    assert out.isna().sum() == 0
    assert imp.n_imputed_ == hourly_gappy.isna().sum()
    observed = hourly_gappy.notna()
    pd.testing.assert_series_equal(out[observed], hourly_gappy[observed], check_freq=False)


def test_imputer_handles_edge_gaps_and_missing_timestamps(hourly):
    y = hourly.copy()
    y.iloc[:3] = np.nan
    y.iloc[-2:] = np.nan
    y = y.drop(y.index[100:110])  # missing timestamps, not just NaNs
    out = IMPUTERS.create("linear").fit(y).transform(y)
    assert out.isna().sum() == 0 and len(out) == len(hourly)


def test_seasonal_imputer_beats_ffill_on_long_gaps(hourly):
    bench = ImputationBenchmark(
        {"ffill": IMPUTERS.create("ffill"), "seasonal": IMPUTERS.create("seasonal")},
        gap_lengths=(12,),
        n_gaps=10,
    )
    res = bench.run(hourly).set_index("imputer")
    assert res.loc["seasonal", "mae"] < res.loc["ffill", "mae"]
    assert set(ImputationBenchmark.pivot(res.reset_index()).columns) == {12}


def test_imputer_rejects_all_nan(hourly):
    with pytest.raises(ValueError):
        IMPUTERS.create("ffill").fit(hourly * np.nan)


def test_expanding_splitter_is_chronological_and_leak_free(hourly):
    sp = ExpandingWindowSplitter(initial_train_size=500, horizon=24, step=48)
    splits = list(sp.split(hourly))
    assert splits[0].train == slice(0, 500)
    for s in splits:
        assert s.train.start == 0 and s.train.stop == s.test.start and s.horizon == 24
        assert s.test.stop <= len(hourly)
    assert sp.get_n_splits(hourly) == len(splits)
    table = sp.describe(hourly)
    assert (table.train_end < table.test_start).all()


def test_sliding_splitter_fixed_train_size_and_n_folds(hourly):
    sp = SlidingWindowSplitter(train_size=300, horizon=24, n_folds=4)
    splits = list(sp.split(hourly))
    assert len(splits) == 4
    assert all(s.train_size == 300 for s in splits)
    assert splits[-1].test.stop <= len(hourly)
    assert [s.train.start for s in splits] == sorted(s.train.start for s in splits)
    assert all(
        b.train.start - a.train.start == 24 for a, b in zip(splits, splits[1:], strict=False)
    )


def test_splitter_errors(hourly):
    with pytest.raises(ValueError):
        list(ExpandingWindowSplitter(len(hourly), horizon=24).split(hourly))
    with pytest.raises(ValueError):
        list(ExpandingWindowSplitter(100, horizon=0).split(hourly))


def test_supervised_window_generator(small):
    X, Y, idx = SupervisedWindowGenerator(window=3, horizon=2).transform(small)
    assert X.shape == (6, 3) and Y.shape == (6, 2)
    np.testing.assert_array_equal(X[0], [0, 1, 2])
    np.testing.assert_array_equal(Y[0], [3, 4])
    assert idx[0] == small.index[3]
    win = SupervisedWindowGenerator(window=4, stride=2).windows(small)
    assert list(win.columns) == ["t-3", "t-2", "t-1", "t-0"]
    assert win.index[0] == small.index[3] and win.iloc[0, -1] == 3


def test_seasonal_imputer_respects_level_shift_and_bounds(hourly):
    # a quiet period (e.g. a holiday) at 20% of the usual level with a long outage inside
    y = hourly.copy()
    y.iloc[400:700] *= 0.2
    y.iloc[480:600] = np.nan
    imp = IMPUTERS.create("seasonal").fit(y)
    out = imp.transform(y)
    assert imp.mode_ == "multiplicative"
    assert out.min() >= y.min() and out.max() <= y.max()
    # the fill follows the quiet level, not the usual one
    assert out.iloc[480:600].mean() < 0.4 * hourly.iloc[480:600].mean()
    additive = IMPUTERS.create("seasonal", mode="additive").fit(y)
    assert additive.mode_ == "additive"
    with pytest.raises(ValueError):
        IMPUTERS.create("seasonal", mode="bogus").fit(y)
