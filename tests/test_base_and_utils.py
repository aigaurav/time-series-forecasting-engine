import numpy as np
import pandas as pd
import pytest

from tsengine.base import NotFittedError
from tsengine.models import NaiveForecaster, XGBoostForecaster
from tsengine.utils import (
    Registry,
    check_series,
    future_index,
    infer_freq,
    regularize,
    steps_per_period,
)


def test_get_set_params_and_clone_are_independent():
    m = XGBoostForecaster(lags=[1, 2], model_params={"n_estimators": 10})
    assert m.get_params()["lags"] == [1, 2]
    c = m.clone()
    assert c is not m and c.get_params() == m.get_params()
    c.model_params["n_estimators"] = 99
    assert m.model_params["n_estimators"] == 10  # deep-copied
    m.set_params(strategy="direct")
    assert m.strategy == "direct"
    with pytest.raises(ValueError):
        m.set_params(not_a_param=1)


def test_repr_shows_non_default_params():
    assert repr(XGBoostForecaster(lags=[1])) == "XGBoostForecaster(lags=[1])"


def test_not_fitted_error():
    with pytest.raises(NotFittedError):
        NaiveForecaster().predict(3)


def test_check_series_validates_and_sets_freq(small):
    shuffled = small.sample(frac=1, random_state=0)
    out = check_series(shuffled)
    assert out.index.is_monotonic_increasing and out.index.freqstr == "D"
    with pytest.raises(TypeError):
        check_series(small.reset_index(drop=True))
    with pytest.raises(TypeError):
        check_series([1, 2, 3])
    with pytest.raises(ValueError):
        check_series(small.where(small > 2), allow_nan=False)
    dup = pd.concat([small, small.iloc[:1]])
    with pytest.raises(ValueError):
        check_series(dup)


def test_regularize_inserts_missing_timestamps(small):
    holes = small.drop(small.index[[3, 4]])
    assert infer_freq(holes.index) == "D"
    reg = regularize(holes)
    assert len(reg) == 10 and reg.isna().sum() == 2


def test_future_index_and_steps():
    idx = future_index(pd.Timestamp("2024-01-01 23:30"), "30min", 3)
    assert list(idx.strftime("%H:%M")) == ["00:00", "00:30", "01:00"]
    assert steps_per_period("30min") == 48
    assert steps_per_period("h", "7D") == 168
    assert steps_per_period("D") == 1


def test_registry():
    reg = Registry("thing")

    @reg.register("Foo")
    class Foo:
        def __init__(self, x=1):
            self.x = x

    assert "foo" in reg and reg.create("FOO", x=3).x == 3
    assert Foo.registry_name == "foo"
    with pytest.raises(KeyError, match="Available: foo"):
        reg.get("bar")
    assert len(reg) == 1


def test_save_and_load_roundtrip(tmp_path, hourly):
    m = NaiveForecaster().fit(hourly)
    path = m.save(tmp_path / "m.joblib")
    loaded = NaiveForecaster.load(path)
    pd.testing.assert_series_equal(loaded.predict(5), m.predict(5))
    assert np.isfinite(loaded.predict(5)).all()
