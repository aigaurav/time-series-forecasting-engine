"""Contract tests: every registered forecaster must honour the BaseForecaster interface."""

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsRegressor

from tsengine.features import (
    CalendarFeatures,
    FeaturePipeline,
    FourierFeatures,
    HolidayFeatures,
    LagFeatures,
    RollingFeatures,
)
from tsengine.models import (
    MODELS,
    ConformalForecaster,
    EnsembleForecaster,
    LightGBMForecaster,
    NaiveForecaster,
    RidgeForecaster,
    SeasonalNaiveForecaster,
    SklearnForecaster,
    XGBoostForecaster,
    create_model,
)

FAST_ML = {"lags": [1, 2, 24, 168], "model_params": {"n_estimators": 30}}


def make(name):
    if name == "ensemble":
        return EnsembleForecaster([NaiveForecaster(), SeasonalNaiveForecaster(24)])
    if name == "conformal":
        return ConformalForecaster(SeasonalNaiveForecaster(24), horizon=12, n_calibration_folds=5)
    if name == "sklearn":
        return SklearnForecaster(regressor=KNeighborsRegressor(5), lags=[1, 24])
    if name == "ridge":
        return RidgeForecaster(lags=[1, 2, 24, 168])
    if name in {"xgboost", "lightgbm", "random_forest"}:
        return create_model(name, **FAST_ML)
    if name == "arima":
        return create_model(name, max_train_size=500)
    return create_model(name)


@pytest.mark.parametrize("name", MODELS.names())
def test_fit_predict_contract(name, hourly):
    model = make(name)
    assert not model.is_fitted
    out = model.fit(hourly).predict(12)
    assert model.is_fitted
    assert isinstance(out, pd.Series) and len(out) == 12
    assert out.index[0] == hourly.index[-1] + pd.Timedelta(hours=1)
    assert out.index.freqstr == "h"
    assert np.isfinite(out.to_numpy()).all()
    # polymorphic update: forecasts now start after the new data
    model.update(hourly.iloc[-24:].set_axis(hourly.index[-24:] + pd.Timedelta(hours=24)))
    after = model.predict(6)
    assert after.index[0] == hourly.index[-1] + pd.Timedelta(hours=25)
    # clone is unfitted with the same params
    c = model.clone()
    assert not c.is_fitted and type(c) is type(model)


@pytest.mark.parametrize("name", ["seasonal_naive", "holt_winters", "theta", "xgboost", "ridge"])
def test_models_beat_naive_on_seasonal_data(name, hourly):
    train, test = hourly.iloc[:-24], hourly.iloc[-24:]
    err = lambda m: np.mean(np.abs(m.fit(train).predict(24).to_numpy() - test.to_numpy()))  # noqa: E731
    assert err(make(name)) < err(NaiveForecaster())


def test_seasonal_naive_repeats_last_season(small):
    m = SeasonalNaiveForecaster(season_length=3).fit(small)
    np.testing.assert_array_equal(m.predict(5).to_numpy(), [7, 8, 9, 7, 8])


def test_predict_rejects_bad_horizon(hourly):
    m = NaiveForecaster().fit(hourly)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            m.predict(bad)


def test_fit_rejects_nan_and_irregular(hourly):
    with pytest.raises(ValueError):
        NaiveForecaster().fit(hourly.where(hourly > hourly.median()))
    with pytest.raises(ValueError):
        NaiveForecaster().fit(hourly.drop(hourly.index[[5, 50, 51]]))


def test_update_rejects_past_data(hourly):
    m = NaiveForecaster().fit(hourly)
    with pytest.raises(ValueError):
        m.update(hourly.iloc[-5:])


def test_direct_strategy_and_log_transform(hourly):
    m = XGBoostForecaster(strategy="direct", direct_horizon=6, **FAST_ML).fit(hourly)
    assert len(m.regressors_) == 6 and len(m.predict(6)) == 6
    with pytest.raises(ValueError):
        m.predict(7)
    with pytest.raises(ValueError):
        XGBoostForecaster(strategy="direct", **FAST_ML).fit(hourly)
    logm = LightGBMForecaster(target_transform="log1p", **FAST_ML).fit(hourly)
    assert np.isfinite(logm.predict(5)).all()


def test_ml_feature_importances_and_default_lags(hourly):
    m = XGBoostForecaster(model_params={"n_estimators": 20}).fit(hourly)
    imp = m.feature_importances_
    assert set(imp.index) == set(m.feature_names_)
    assert "lag_168" in m.feature_names_ and "lag_24" in m.feature_names_
    assert RidgeForecaster(lags=[1, 24]).fit(hourly).feature_importances_.notna().all()


def test_ml_forecaster_needs_enough_history(hourly):
    with pytest.raises(ValueError, match="needs more than"):
        XGBoostForecaster(**FAST_ML).fit(hourly.iloc[:150])


def test_ensemble_mean_is_average_of_members(hourly):
    a, b = NaiveForecaster(), SeasonalNaiveForecaster(24)
    ens = EnsembleForecaster([a, b]).fit(hourly)
    expected = (a.fit(hourly).predict(10) + b.fit(hourly).predict(10)) / 2
    np.testing.assert_allclose(ens.predict(10), expected)
    assert ens.name == "Ensemble(Naive+SeasonalNaive)"
    assert ens.predict_members(3).shape == (3, 2)
    w = EnsembleForecaster([a, b], weights=[1, 0]).fit(hourly)
    np.testing.assert_allclose(w.predict(4), a.predict(4))


def test_conformal_intervals_widen_and_cover(hourly):
    train, test = hourly.iloc[:-24], hourly.iloc[-24:]
    cf = ConformalForecaster(
        SeasonalNaiveForecaster(24), horizon=24, coverage=0.9, n_calibration_folds=15
    )
    iv = cf.fit(train).predict_interval(24)
    assert (iv.lower <= iv.y_pred).all() and (iv.upper >= iv.y_pred).all()
    coverage = ((test.to_numpy() >= iv.lower) & (test.to_numpy() <= iv.upper)).mean()
    assert coverage >= 0.7
    narrower = cf.predict_interval(24, coverage=0.5)
    assert ((narrower.upper - narrower.lower) <= (iv.upper - iv.lower) + 1e-9).all()
    with pytest.raises(ValueError):
        cf.predict_interval(25)


def test_arima_native_intervals(hourly):
    iv = create_model("arima", max_train_size=500).fit(hourly).predict_interval(12)
    assert list(iv.columns) == ["y_pred", "lower", "upper"] and (iv.upper > iv.lower).all()


def test_features_never_use_current_value(hourly):
    feats = FeaturePipeline(
        [
            LagFeatures([1, 3]),
            RollingFeatures([4]),
            CalendarFeatures(),
            FourierFeatures(("1D",), 2),
            HolidayFeatures(),
        ]
    )
    X = feats.transform(hourly)
    assert feats.lookback == 5
    poisoned = hourly.copy()
    poisoned.iloc[-1] = 1e9  # changing y_t must not change features at t
    pd.testing.assert_series_equal(feats.transform(poisoned).iloc[-1], X.iloc[-1])
    assert X["lag_1"].iloc[10] == hourly.iloc[9]
    assert X["roll4_mean"].iloc[10] == pytest.approx(hourly.iloc[6:10].mean())
    with pytest.raises(ValueError):
        LagFeatures([0]).transform(hourly)


def test_holiday_features_flag_us_holidays():
    idx = pd.date_range("2014-12-24", "2014-12-26 23:00", freq="h")
    h = HolidayFeatures().transform(pd.Series(0.0, index=idx))
    assert h.loc["2014-12-25", "holiday"].eq(1).all()
    assert h.loc["2014-12-24", "holiday_eve"].eq(1).all()
    assert h.loc["2014-12-26", "holiday_after"].eq(1).all()
