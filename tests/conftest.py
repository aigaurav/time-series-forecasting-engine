import warnings

import numpy as np
import pandas as pd
import pytest

from tsengine.data import SyntheticLoader

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def hourly() -> pd.Series:
    """6 weeks of clean hourly data with daily + weekly seasonality."""
    return SyntheticLoader(n_periods=24 * 7 * 6, noise=2.0, seed=1).load()


@pytest.fixture(scope="session")
def hourly_gappy() -> pd.Series:
    return SyntheticLoader(n_periods=24 * 7 * 6, noise=2.0, missing_fraction=0.05, seed=2).load()


@pytest.fixture
def small() -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    return pd.Series(np.arange(10, dtype=float), index=idx, name="small")


@pytest.fixture(scope="session")
def anomalous():
    loader = SyntheticLoader(
        n_periods=24 * 7 * 6, noise=1.5, n_anomalies=8, anomaly_size=30, seed=3
    )
    return loader.load(), loader.anomaly_index_
