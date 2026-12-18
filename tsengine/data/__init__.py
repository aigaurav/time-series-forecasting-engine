"""Dataset loaders. Each loader knows how to download, parse and (optionally) label its data.

Bundled datasets
----------------
``nyc_taxi``             NYC taxi passengers, 30-min, Jul 2014 - Jan 2015 (Numenta Anomaly
                         Benchmark) with 5 labelled anomaly windows.
``machine_temperature``  Industrial machine temperature, 5-min (NAB) with 4 labelled windows.
``household_power``      UCI household global active power, resampled to hourly; contains
                         real gaps (sensor outages) - the imputation showcase.
``synthetic``            Generated series with known seasonality, gaps and injected anomalies.
"""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from abc import abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from tsengine.base import BaseEstimator
from tsengine.utils.registry import Registry
from tsengine.utils.validation import check_series, regularize

DATASETS: Registry[BaseDataLoader] = Registry("dataset")

NAB_BASE = "https://raw.githubusercontent.com/numenta/NAB/master"
UCI_POWER_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"


def data_dir() -> Path:
    return Path(os.environ.get("TSENGINE_DATA_DIR", "data"))


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URLs
        tmp.rename(dest)
    return dest


class BaseDataLoader(BaseEstimator):
    """Loads one univariate series as a float ``pd.Series`` with a DatetimeIndex."""

    def download(self) -> None:  # noqa: B027 - optional
        """Fetch raw files if the dataset is remote (no-op otherwise)."""

    @abstractmethod
    def _load(self) -> pd.Series: ...

    def load(self) -> pd.Series:
        self.download()
        return check_series(self._load())

    def labels(self) -> list[tuple[pd.Timestamp, pd.Timestamp]] | None:
        """Known anomaly windows, if the dataset is labelled."""
        return None


@DATASETS.register("csv")
class CSVLoader(BaseDataLoader):
    """Any CSV with a time column and a value column; optional resampling."""

    def __init__(
        self,
        path: str,
        time_col: str = "timestamp",
        value_col: str = "value",
        resample: str | None = None,
        agg: str = "mean",
    ) -> None:
        self.path = path
        self.time_col = time_col
        self.value_col = value_col
        self.resample = resample
        self.agg = agg

    def _load(self) -> pd.Series:
        df = pd.read_csv(self.path, usecols=[self.time_col, self.value_col])
        y = pd.Series(
            df[self.value_col].to_numpy(dtype=float),
            index=pd.DatetimeIndex(pd.to_datetime(df[self.time_col]), name="timestamp"),
            name=self.value_col,
        ).sort_index()
        if self.resample:
            return getattr(y.resample(self.resample), self.agg)()
        return regularize(y) if pd.infer_freq(y.index) is None else y


class _NABLoader(BaseDataLoader):
    nab_file: str = ""
    series_name: str = "value"

    def _local(self) -> Path:
        return data_dir() / "raw" / Path(self.nab_file).name

    def download(self) -> None:
        _download(f"{NAB_BASE}/data/{self.nab_file}", self._local())
        _download(
            f"{NAB_BASE}/labels/combined_windows.json",
            data_dir() / "raw" / "nab_combined_windows.json",
        )

    def _load(self) -> pd.Series:
        df = pd.read_csv(self._local(), parse_dates=["timestamp"])
        y = pd.Series(
            df["value"].to_numpy(float), index=pd.DatetimeIndex(df["timestamp"], name="timestamp")
        )
        y = y.groupby(level=0).mean()  # a few NAB files repeat timestamps
        return regularize(y.rename(self.series_name))

    def labels(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        self.download()
        windows = json.loads((data_dir() / "raw" / "nab_combined_windows.json").read_text())
        return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in windows[self.nab_file]]


@DATASETS.register("nyc_taxi")
class NYCTaxiLoader(_NABLoader):
    nab_file = "realKnownCause/nyc_taxi.csv"
    series_name = "passengers"


@DATASETS.register("machine_temperature")
class MachineTemperatureLoader(_NABLoader):
    nab_file = "realKnownCause/machine_temperature_system_failure.csv"
    series_name = "temperature"


@DATASETS.register("household_power")
class HouseholdPowerLoader(BaseDataLoader):
    """UCI 'Individual household electric power consumption' (2006-2010), resampled.

    The minute-level file (~2M rows) is parsed once and cached as a small CSV at the
    requested frequency. Periods where the meter reported nothing stay NaN, so the series
    has realistic gaps for the imputers to fill.
    """

    def __init__(self, freq: str = "h") -> None:
        self.freq = freq

    def _cache(self) -> Path:
        return data_dir() / "processed" / f"household_power_{self.freq}.csv"

    def download(self) -> None:
        if self._cache().exists():
            return
        archive = _download(UCI_POWER_URL, data_dir() / "raw" / "household_power.zip")
        with zipfile.ZipFile(archive) as zf, zf.open("household_power_consumption.txt") as fh:
            raw = pd.read_csv(
                fh,
                sep=";",
                usecols=["Date", "Time", "Global_active_power"],
                na_values=["?"],
                dtype={"Date": str, "Time": str, "Global_active_power": float},
            )
        ts = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
        minute = pd.Series(raw["Global_active_power"].to_numpy(), index=ts).sort_index()
        # an hour is only "observed" if at least half of its minutes were recorded
        grouped = minute.resample(self.freq)
        out = grouped.mean().where(grouped.count() >= grouped.size() / 2)
        self._cache().parent.mkdir(parents=True, exist_ok=True)
        out.rename("global_active_power_kw").to_frame().rename_axis("timestamp").to_csv(
            self._cache()
        )

    def _load(self) -> pd.Series:
        df = pd.read_csv(self._cache(), parse_dates=["timestamp"], index_col="timestamp")
        return regularize(df.iloc[:, 0])


@DATASETS.register("synthetic")
class SyntheticLoader(BaseDataLoader):
    """Trend + daily + weekly seasonality + noise, with optional gaps and anomalies.

    The ground truth is kept on the instance (``anomaly_index_``, ``missing_index_``) so
    tests can check that imputers and detectors recover it.
    """

    def __init__(
        self,
        n_periods: int = 24 * 7 * 12,
        freq: str = "h",
        start: str = "2024-01-01",
        level: float = 100.0,
        trend: float = 0.01,
        daily_amplitude: float = 20.0,
        weekly_amplitude: float = 10.0,
        noise: float = 3.0,
        missing_fraction: float = 0.0,
        n_anomalies: int = 0,
        anomaly_size: float = 40.0,
        seed: int = 0,
    ) -> None:
        self.n_periods = n_periods
        self.freq = freq
        self.start = start
        self.level = level
        self.trend = trend
        self.daily_amplitude = daily_amplitude
        self.weekly_amplitude = weekly_amplitude
        self.noise = noise
        self.missing_fraction = missing_fraction
        self.n_anomalies = n_anomalies
        self.anomaly_size = anomaly_size
        self.seed = seed

    def _load(self) -> pd.Series:
        rng = np.random.default_rng(self.seed)
        idx = pd.date_range(self.start, periods=self.n_periods, freq=self.freq, name="timestamp")
        hours = (idx - idx[0]).total_seconds().to_numpy() / 3600
        values = (
            self.level
            + self.trend * np.arange(self.n_periods)
            + self.daily_amplitude * np.sin(2 * np.pi * hours / 24)
            + self.weekly_amplitude * np.sin(2 * np.pi * hours / (24 * 7))
            + rng.normal(0, self.noise, self.n_periods)
        )
        y = pd.Series(values, index=idx, name="synthetic")
        self.anomaly_index_ = pd.DatetimeIndex([])
        if self.n_anomalies:
            pos = rng.choice(
                np.arange(self.n_periods // 4, self.n_periods), self.n_anomalies, replace=False
            )
            signs = rng.choice([-1.0, 1.0], self.n_anomalies)
            y.iloc[pos] += signs * self.anomaly_size
            self.anomaly_index_ = idx[np.sort(pos)]
        self.missing_index_ = pd.DatetimeIndex([])
        if self.missing_fraction:
            n_missing = int(self.missing_fraction * self.n_periods)
            pos = rng.choice(np.arange(1, self.n_periods - 1), n_missing, replace=False)
            y.iloc[pos] = np.nan
            self.missing_index_ = idx[np.sort(pos)]
        return y


def load_dataset(name: str, **params) -> pd.Series:
    """``load_dataset("nyc_taxi")`` -> pd.Series (downloads on first use)."""
    return DATASETS.create(name, **params).load()


def get_loader(name: str, **params) -> BaseDataLoader:
    return DATASETS.create(name, **params)


__all__ = [
    "DATASETS",
    "BaseDataLoader",
    "CSVLoader",
    "HouseholdPowerLoader",
    "MachineTemperatureLoader",
    "NYCTaxiLoader",
    "SyntheticLoader",
    "data_dir",
    "get_loader",
    "load_dataset",
]
